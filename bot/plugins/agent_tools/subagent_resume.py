"""Продолжение законченного запуска субагента из сохранённой истории (action=resume)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

from ...tool_result import tool_result_content
from .subagent_evidence import CheckLog, _command_text, _parse_args
from .subagent_groups import (
    MAX_PENDING_SUBAGENTS,
    MIN_OUTPUT_TOKENS,
    SHUTTING_DOWN_ERROR,
    Member,
    SubagentGroup,
)
from .subagents import (
    ASK_PARENT_TOOL,
    INTERNAL_PUBLISH_TOOL,
    _model_choices_for_helper,
    _truncate_subagent_text,
)

_UNFINISHED_CALL_RESULT = json.dumps({
    "success": False,
    "interrupted": True,
    "error": (
        "The run stopped before this call returned. It may have executed fully, partly or not at all. "
        "Check the current state before repeating it."
    ),
})


class ResumedCheckLog(CheckLog):
    """Журнал команд, в котором уже есть команды прежних попыток."""

    def __init__(self, previous: List[Dict[str, Any]]) -> None:
        super().__init__()
        self._records = [dict(item) for item in previous if "omitted" not in item]
        self._omitted = sum(item.get("omitted", 0) for item in previous)

    def export(self) -> List[Dict[str, Any]]:
        result = super().export()
        if not self._omitted:
            return result
        omitted = self._omitted
        if result and "omitted" in result[-1]:
            omitted += result.pop()["omitted"]
        return [*result, {"omitted": omitted}]


def _unfinished_calls(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Вызовы последнего ответа модели, на которые в истории нет результата."""
    answered = set()
    for message in reversed(messages):
        if message.get("role") == "tool":
            answered.add(message.get("tool_call_id"))
        elif message.get("tool_calls"):
            return [call for call in message["tool_calls"] if call["id"] not in answered]
    return []


class _SubagentResumeMixin:
    """manage_subagents action=resume."""

    # Предоставляют класс плагина и другие его части:
    _background_subagent_done: Any
    _background_subagent_tasks: Any
    _estimate_subagent_tokens: Any
    _history_tool_names: Any
    _narrow_subagent_allowed_plugins: Any
    _remember_subagent_group: Any
    _run_group_member: Any
    _set_group_notice: Any
    _subagent_input_budget: Any
    _subagent_registry: Any
    _subagent_spec_name: Any
    _subagent_groups: Dict[str, SubagentGroup]
    _subagent_tools: Any
    _trim_subagent_messages_to_context_budget: Any

    async def _resume_subagent(
        self,
        helper,
        run_id: str,
        *,
        scope: str,
        request_context,
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        def fail(error: str) -> Dict[str, Any]:
            return {"success": False, "action": "resume", "run_id": run_id, "error": error}

        registry = self._subagent_registry
        if registry.closed:
            return fail(SHUTTING_DOWN_ERROR)
        # Всё, что проверено до await, после них сверяется заново
        resets = registry._scope_resets.get(scope, 0)
        record = registry.get_run(run_id, scope=scope)
        if record is None:
            return fail(f"Subagent run '{run_id}' not found")
        if not record.is_finished:
            return fail(f"Subagent run '{run_id}' is still running (status: {record.status})")
        attempt = record.attempt
        text = str(kwargs.get("text") or "").strip()
        if record.status == "completed" and not text:
            return fail("This run completed successfully; pass a new instruction in text to continue it")
        settings = record.settings
        if not settings:
            return fail("This run has no saved settings; start a new subagent")

        history, observed_paths = record.transcript, record.observed_paths
        if history is None and registry.store is not None:
            saved = await registry.store.fetch_transcript(run_id, scope)
            if saved is not None:
                history, observed_paths = saved["messages"], saved["observed_paths"]
        if not history or "tool_names" not in settings:
            return fail("This run has no saved history (it did not start working); start a new subagent")
        if record.model not in _model_choices_for_helper(helper):
            return fail(f"Model '{record.model}' used by this run is no longer available")

        # Права берём сегодняшние; ошибка их проверки не превращается в пустой или полный набор
        chat_id = getattr(request_context, "chat_id", None) or kwargs.get("chat_id")
        user_id = getattr(request_context, "user_id", None) or kwargs.get("user_id")
        session_id = getattr(request_context, "session_id", None) or kwargs.get("session_id")
        try:
            parent_allowed = list(await helper.resolve_allowed_plugins(chat_id, session_id, user_id))
        except Exception as exc:
            return fail(f"Cannot check permissions: {type(exc).__name__}")
        item = settings["item"]
        tools, allowed_now = self._subagent_tools(
            helper,
            record.model,
            parent_allowed_plugins=self._narrow_subagent_allowed_plugins(
                parent_allowed, item.get("allowed_plugins")
            ),
        )
        first = set(settings["tool_names"])
        available = first & (allowed_now - {INTERNAL_PUBLISH_TOOL, ASK_PARENT_TOOL})
        missing = sorted((first - available) & set(self._history_tool_names(helper, history)))
        if missing:
            return fail(f"Tools used by this run are no longer available: {', '.join(missing)}")
        if first and not available:
            return fail("None of this run's tools are available now")

        group_id = record.group_id
        group = self._subagent_groups.get(group_id)
        if group is None:
            group = await self._load_subagent_group(group_id, scope)
        # Дальше до создания задачи нет await: проверки и захват запуска неразделимы
        group = self._subagent_groups.get(group_id) or group
        if registry.closed:
            return fail(SHUTTING_DOWN_ERROR)
        current = registry.get_run(run_id, scope=scope)
        if current is None or resets != registry._scope_resets.get(scope, 0):
            return fail(f"Subagent run '{run_id}' not found")
        if not current.is_finished:
            return fail(f"Subagent run '{run_id}' is still running (status: {current.status})")
        if current is not record or current.attempt != attempt:
            return fail(f"Subagent run '{run_id}' changed while preparing, check its status")
        if group is None or group.scope != scope:
            return fail("The group of this run is no longer available; start a new subagent")
        member = next(
            (m for m in group.members if m.record is not None and m.record.run_id == run_id), None
        )
        stopping = group.stopped_reason is not None and not group.done.is_set()
        if stopping or (member is not None and member.task is not None and not member.task.done()):
            return fail(f"Subagent run '{run_id}' is still stopping, retry shortly")
        if sum(g.pending_count() for g in self._subagent_groups.values()) >= MAX_PENDING_SUBAGENTS:
            return fail(f"At most {MAX_PENDING_SUBAGENTS} unfinished subagents are allowed")

        previous_status, previous_error = record.status, record.error
        unfinished = _unfinished_calls(history)
        messages = list(history) + [
            {"role": "tool", "tool_call_id": call["id"], "content": _UNFINISHED_CALL_RESULT}
            for call in unfinished
        ]
        if previous_status == "completed":
            notice = "[Resumed] Your previous run completed; the parent asks you to continue."
        else:
            notice = (
                f"[Resumed] This run stopped ({previous_status}: {previous_error}) and now continues. "
                "Your last step may have been partly executed: before repeating any action with side "
                "effects, check its current state."
            )
        notice += (
            " The history above is your own earlier work; files and state may have changed since. "
            "You have a new tool-round budget; earlier notices about it no longer apply."
        )
        if text:
            notice += f"\n\nInstruction from the parent:\n{text}"
        messages.append({"role": "user", "content": notice})
        if group.token_budget is not None:
            # Заведомо не влезающий запрос остановил бы всю группу; чужие брони временные и не в счёт
            trimmed = [dict(message) for message in messages]
            self._trim_subagent_messages_to_context_budget(
                trimmed, self._subagent_input_budget(helper.get_output_max_tokens())
            )
            specs = [
                spec for spec in tools or []
                if self._subagent_spec_name(helper, spec) in available | {INTERNAL_PUBLISH_TOOL}
            ]
            estimate = self._estimate_subagent_tokens(trimmed) + len(tool_result_content(specs)) // 3
            if group.token_budget - group.tokens_used < estimate + MIN_OUTPUT_TOKENS:
                return fail(f"Group token budget is exhausted ({group.tokens_used}/{group.token_budget})")
        record, error = registry.reopen_run(run_id, scope=scope)
        if record is None:
            return fail(error)

        resume = {
            "model": record.model,
            "messages": messages,
            "observed_paths": observed_paths,
            "tool_names": sorted(available),
            "published": [dict(entry) for entry in record.published],
            "checks": ResumedCheckLog(record.executed_checks),
            "rounds_used": record.rounds_used,
            # С первой попытки: файлы прежних тоже результат запуска
            "started_wall": record.created_at,
        }

        # Пока в группе кто-то работает, её владелец, режим и адрес уведомления не меняются
        if not group.pending_count():
            group.status = "running"
            group.done.clear()
            group.stopped_reason = group.finished_at = group.request_key = None
            group.background = True
            group.notified = group.parent_read = False
            group.origin_request_id = getattr(request_context, "request_id", None)
            group.reply_to_message_id = getattr(request_context, "message_id", None)
            self._set_group_notice(group, request_context, record.chat_id)
        # В группе, которую ждёт родитель, отвечать на вопросы субагента некому
        record.background = group.background

        new_member = Member(item=item, subagent_id=record.subagent_id, role=record.role, record=record)
        if member is None:
            group.members.append(new_member)
        else:
            group.members[group.members.index(member)] = new_member
        new_member.task = asyncio.get_running_loop().create_task(self._run_group_member(
            group,
            new_member,
            helper,
            item,
            settings["shared_context"],
            {"chat_id": chat_id, "user_id": user_id, "session_id": session_id},
            settings["max_rounds"],
            request_context=request_context,
            parent_allowed_plugins=parent_allowed,
            map_reduce_contract=settings["map_reduce_contract"],
            plan_constraints_block=settings["plan_constraints_block"],
            run_id=run_id,
            allow_ask_parent=group.background,
            resume=resume,
        ))
        registry.attach_task(run_id, new_member.task)
        new_member.task.add_done_callback(group.member_done)
        new_member.task.add_done_callback(self._background_subagent_done)
        self._background_subagent_tasks.add(new_member.task)
        self._remember_subagent_group(group)
        group.save()

        response: Dict[str, Any] = {
            "success": True,
            "action": "resume",
            "run_id": run_id,
            "group_id": group.group_id,
            "status": record.status,
            "previous_status": previous_status,
            "rounds_used": record.rounds_used,
            "max_rounds": record.max_rounds,
        }
        if first - available:
            response["unavailable_tools"] = sorted(first - available)
        if previous_status != "completed":
            # Ответ уходит в историю чата: секреты скрываем до обрезки
            calls = ", ".join(
                _truncate_subagent_text(
                    f"{call['function']['name']} {_command_text(_parse_args(call['function']['arguments']))}", 200
                )
                for call in unfinished
            )
            response["warning"] = (
                "Resumed from the last saved step. The unfinished step may have been partly executed"
                f"{': ' + calls if calls else ''}. Verify side effects before repeating them."
            )
        return response

    async def _load_subagent_group(self, group_id: Optional[str], scope: str) -> Optional[SubagentGroup]:
        """Поднимает из базы законченную группу вместе с её запусками."""
        registry = self._subagent_registry
        store = registry.store
        resets = registry._scope_resets.get(scope, 0)
        row = await store.fetch_group(group_id, scope) if store is not None and group_id else None
        if row is None:
            return None
        rows = await store.fetch_group_runs(group_id, scope)
        # Сброс сессии или остановка во время чтения: удалённые запуски в память не возвращаем
        if registry.closed or resets != registry._scope_resets.get(scope, 0):
            return None
        registry.restore(rows)
        group = SubagentGroup(
            registry=registry,
            background=bool(row["background"]),
            **{key: row[key] for key in (
                "group_id", "scope", "chat_id", "user_id", "session_id", "status",
                "token_budget", "tokens_used", "stop_on_error", "created_at",
            )},
        )
        group.members = [
            Member(item=(r.settings or {}).get("item") or {}, subagent_id=r.subagent_id, role=r.role, record=r)
            for r in sorted(
                (r for r in registry.list_runs(scope) if r.group_id == group_id), key=lambda r: r.position
            )
        ]
        return group
