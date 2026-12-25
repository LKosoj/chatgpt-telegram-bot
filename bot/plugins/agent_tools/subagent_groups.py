"""Группы субагентов: очередь, общий бюджет токенов, остановка при ошибке, защита от повторов.

Каждый вызов run_subagents — одна группа. Сам субагент выполняется в
``subagents.py::_SubagentsMixin._run_one_subagent``.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ...ai_provider import ProviderError
from ...request_context import GoalTokenBudgetExceeded
from .subagents import FRAMEWORK_TOOL_ARGS, _int_env, _truncate_subagent_text

logger = logging.getLogger(__name__)

SUBAGENT_GROUP_PARALLELISM = _int_env("SUBAGENT_GROUP_PARALLELISM", 5, minimum=1, maximum=50)
SUBAGENT_GLOBAL_PARALLELISM = _int_env("SUBAGENT_GLOBAL_PARALLELISM", 10, minimum=1, maximum=100)
MAX_PENDING_SUBAGENTS = 200
SHUTTING_DOWN_ERROR = "Subagents cannot start: the bot is shutting down"
MIN_GROUP_TOKEN_BUDGET = 10000
MIN_OUTPUT_TOKENS = 256
# Меньше общего предела ответа инструмента (120000): иначе он заменит словарь заглушкой.
RESPONSE_MAX_CHARS = 100_000
KEPT_FINISHED_GROUPS = 50
STOP_ON_ERROR = ("critical", "any", "never")

_MIN_RESULT_CHARS = 1000
# Последние ступени урезания ответа: длины в символах готового JSON
_MIN_ERROR_CHARS = 200
_MIN_LABEL_CHARS = 40
_MIN_COMMAND_CHARS = 20
_CANCEL_REASONS = frozenset({"user_cancel", "parent_cancelled", "goal_cancelled", "session_reset"})
_TRUNCATED_HINT = 'Get the full result: manage_subagents(action="result", run_id=...)'


class GroupTokenBudgetExceeded(Exception):
    pass


def critical_reason(exc: Optional[BaseException]) -> Optional[str]:
    """Причина, по которой нет смысла продолжать остальные запуски группы."""
    if isinstance(exc, GoalTokenBudgetExceeded):
        return "goal_token_budget_exhausted"
    if isinstance(exc, GroupTokenBudgetExceeded):
        return "group_token_budget_exhausted"
    if not isinstance(exc, ProviderError):
        return None
    # HTTP-статус есть только у исходной ошибки клиента, спрятанной в __cause__
    cause = exc.__cause__
    status = getattr(cause, "status_code", None)
    if status in (401, 402, 403):
        return f"provider_http_{status}"
    if status == 429 and "insufficient_quota" in (getattr(cause, "code", None), getattr(cause, "type", None)):
        return "insufficient_quota"
    return None


@dataclass
class Member:
    item: Dict[str, Any]
    subagent_id: str
    role: str
    record: Any = None
    task: Optional[asyncio.Task] = None
    # Модель уже ответила, идёт сбор результата: остановка группы такой запуск не отменяет
    finishing: bool = False
    cancel_error: str = ""


@dataclass
class SubagentGroup:
    group_id: str
    scope: str
    chat_id: Any = None
    user_id: Any = None
    session_id: Optional[str] = None
    reply_to_message_id: Optional[int] = None
    origin_request_id: Optional[str] = None
    request_key: Optional[str] = None
    token_budget: Optional[int] = None
    stop_on_error: str = "critical"
    background: bool = False
    registry: Any = None
    status: str = "running"
    tokens_used: int = 0
    reserved: int = 0
    # Подменяется при каждом освобождении брони: ждущий не пропустит сигнал
    released: asyncio.Event = field(default_factory=asyncio.Event)
    stopped_reason: Optional[str] = None
    # Сессию сбросили: строку группы в базу больше не пишем
    discarded: bool = False
    members: List[Member] = field(default_factory=list)
    semaphore: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(SUBAGENT_GROUP_PARALLELISM))
    done: asyncio.Event = field(default_factory=asyncio.Event)
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    # Сообщение в чат о конце фоновой группы
    notify: bool = False
    turn_key: Any = None
    notified: bool = False
    parent_read: bool = False
    on_finished: Optional[Callable[[SubagentGroup], None]] = None

    @property
    def is_running(self) -> bool:
        return not self.done.is_set() and self.stopped_reason is None and not self.discarded

    def pending_count(self) -> int:
        return sum(1 for m in self.members if m.task is not None and not m.task.done())

    # --- бюджет ---

    async def reserve(self, input_estimate: int, max_tokens: Any) -> Any:
        """Резервирует вход запроса и возвращает max_tokens, влезающий в остаток бюджета."""
        if self.token_budget is None:
            return max_tokens
        while True:
            remaining = self.token_budget - self.tokens_used - self.reserved - input_estimate
            if remaining >= MIN_OUTPUT_TOKENS:
                break
            # Пока мешают чужие брони, бюджет не кончился: ждём их освобождения
            if not self.reserved:
                raise GroupTokenBudgetExceeded(
                    f"Group token budget exhausted: used {self.tokens_used} of {self.token_budget}"
                )
            await self.released.wait()
            if self.stopped_reason:
                raise asyncio.CancelledError
        self.reserved += input_estimate
        return min(max_tokens, remaining) if isinstance(max_tokens, int) else remaining

    def release(self, input_estimate: int) -> None:
        if self.token_budget is not None:
            self.reserved -= input_estimate
            self.released.set()
            self.released = asyncio.Event()

    # --- остановка и завершение ---

    def stop(self, message: str, reason: str) -> bool:
        """Отменяет ждущие и работающие запуски; готовые результаты остаются."""
        if self.stopped_reason is not None or self.done.is_set():
            return False
        self.stopped_reason = reason
        current = asyncio.current_task()
        for member in self.members:
            task = member.task
            if task is None or task.done() or task is current or member.finishing:
                continue
            member.cancel_error = message
            # Раньше task.cancel(): причину отмены в записи определяет тот, кто первым её закончил
            if member.record is not None:
                self.registry.mark_finished(member.record.run_id, status="cancelled", error=message)
            task.cancel()
        return True

    def on_error(self, exc: Optional[BaseException]) -> None:
        if self.stop_on_error == "never":
            return
        reason = critical_reason(exc)
        if reason:
            self.stop(f"Group stopped: {reason}", reason)
        elif self.stop_on_error == "any":
            self.stop("Group stopped: a subagent failed", "subagent_error")

    def member_status(self, member: Member) -> str:
        if member.record is not None:
            return member.record.status
        task = member.task
        if task is None or not task.done():
            return "running"
        return "cancelled" if task.cancelled() else task.result()["status"]

    def counts(self) -> Dict[str, int]:
        return {"total": len(self.members), **Counter(self.member_status(m) for m in self.members)}

    def _final_status(self) -> str:
        statuses = [self.member_status(m) for m in self.members]
        if "interrupted" in statuses:
            return "interrupted"
        if self.stopped_reason in _CANCEL_REASONS:
            return "cancelled"
        if all(s == "completed" for s in statuses):
            return "completed"
        if "completed" in statuses:
            return "partial"
        if self.stopped_reason is None and all(s == "cancelled" for s in statuses):
            return "cancelled"
        return "failed"

    def member_done(self, _task: asyncio.Task) -> None:
        if self.done.is_set() or self.pending_count():
            return
        self.status = self._final_status()
        self.finished_at = time.time()
        self.save()
        self.done.set()
        if self.on_finished is not None:
            self.on_finished(self)

    def save(self) -> None:
        store = getattr(self.registry, "store", None)
        if store is None or self.discarded:
            return
        store.save_group({
            "group_id": self.group_id,
            "scope": self.scope,
            "chat_id": self.chat_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "reply_to_message_id": self.reply_to_message_id,
            "status": self.status,
            "token_budget": self.token_budget,
            "tokens_used": self.tokens_used,
            "stop_on_error": self.stop_on_error,
            "background": int(self.background),
            "total": len(self.members),
            "stopped_reason": self.stopped_reason,
            "notified": int(self.notified),
            "created_at": self.created_at,
            "updated_at": time.time(),
            "finished_at": self.finished_at,
        })

    def view(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "status": self.status,
            "counts": self.counts(),
            "tokens_used": self.tokens_used,
            "token_budget": self.token_budget,
            "stopped_reason": self.stopped_reason,
        }


def record_entry(record: Any) -> Dict[str, Any]:
    """Результат запуска в формате элемента ``subagents`` из run_subagents."""
    entry: Dict[str, Any] = {
        "id": record.subagent_id,
        "role": record.role,
        "status": record.status,
        "executed_checks": [dict(item) for item in record.executed_checks],
        "published": [dict(item) for item in record.published],
        "model": record.model,
        "rounds_used": record.rounds_used,
        "duration_ms": record.duration_ms,
        "run_id": record.run_id,
    }
    if record.result is not None:
        entry["result"] = record.result
    if record.error is not None:
        entry["error"] = record.error
    if record.partial_artifacts:
        entry["partial_artifacts"] = list(record.partial_artifacts)
    return entry


def _member_entry(member: Member) -> Dict[str, Any]:
    task = member.task
    assert task is not None and task.done()
    if not task.cancelled():
        return task.result()
    if member.record is not None:
        entry = record_entry(member.record)
    else:
        entry = {"id": member.subagent_id, "role": member.role, "status": "cancelled", "error": member.cancel_error}
    map_key = member.item.get("map_key")
    if map_key:
        entry["map_key"] = str(map_key).strip()
    return entry


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str))


def _compact_checks(checks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Убирает успешные проверки и вывод команд; неуспешные и с неизвестным исходом остаются."""
    kept: List[Dict[str, Any]] = []
    omitted = 0
    for check in checks:
        if "omitted" in check:
            omitted += check["omitted"]
        elif check.get("success") is True:
            omitted += 1
        else:
            short = {key: value for key, value in check.items() if key != "output_tail"}
            if isinstance(short.get("command"), str):
                short["command"] = _truncate_subagent_text(short["command"], 60)
            kept.append(short)
    if omitted:
        kept.append({"omitted": omitted})
    return kept


def _clip_json(value: Any, limit: int) -> Any:
    """Обрезает строку так, чтобы и с экранированием она занимала не больше limit."""
    if not isinstance(value, str):
        return value
    length = limit
    short = _truncate_subagent_text(value, length)
    while _size(short) > limit + 2:
        length -= max(1, length // 8)
        short = _truncate_subagent_text(value, length)
    return short


def fit_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """Укладывает ответ с ``subagents`` в RESPONSE_MAX_CHARS, деля место под result поровну."""
    originals = response["subagents"]
    entries = [dict(entry) for entry in originals]
    response = {**response, "subagents": entries}
    for entry in entries:
        if isinstance(entry.get("error"), str):
            entry["error"] = _truncate_subagent_text(entry["error"], 1000)
    if _size(response) <= RESPONSE_MAX_CHARS:
        return response

    texts = [entry.get("result") for entry in entries]
    longest = max((len(text) for text in texts if isinstance(text, str)), default=0)

    def cap_results(cap: int) -> bool:
        truncated = False
        for entry, text in zip(entries, texts, strict=True):
            if isinstance(text, str) and len(text) > cap:
                entry["result"] = _truncate_subagent_text(text, cap)
                entry["result_truncated"] = truncated = True
            elif isinstance(text, str):
                entry["result"] = text
                entry.pop("result_truncated", None)
        if truncated:
            response["truncated_hint"] = _TRUNCATED_HINT
        return _size(response) <= RESPONSE_MAX_CHARS

    def search(floor: int) -> bool:
        low, high = floor, max(floor, longest)
        while low < high:
            middle = (low + high + 1) // 2
            if cap_results(middle):
                low = middle
            else:
                high = middle - 1
        return cap_results(low)

    def shrink_published() -> None:
        for entry in entries:
            if entry.get("published"):
                entry["published"] = [
                    {k: _truncate_subagent_text(v, 200) if isinstance(v, str) else v for k, v in item.items()}
                    for item in entry["published"][:5]
                ]
            if entry.get("partial_artifacts"):
                entry["partial_artifacts"] = entry["partial_artifacts"][:5]

    def shrink_checks() -> None:
        for entry in entries:
            if entry.get("executed_checks"):
                entry["executed_checks"] = _compact_checks(entry["executed_checks"])

    def omit_artifacts() -> None:
        response["truncated_hint"] = _TRUNCATED_HINT
        for entry, source in zip(entries, originals, strict=True):
            for key in ("published", "partial_artifacts"):
                if source.get(key):
                    entry[key] = [{"omitted": len(source[key])}]

    def shorten_texts() -> None:
        for entry in entries:
            if "error" in entry:
                entry["error"] = _clip_json(entry["error"], _MIN_ERROR_CHARS)
            for key in ("id", "role", "map_key"):
                if key in entry:
                    entry[key] = _clip_json(entry[key], _MIN_LABEL_CHARS)
            for check in entry.get("executed_checks") or []:
                if "command" in check:
                    check["command"] = _clip_json(check["command"], _MIN_COMMAND_CHARS)
        if "map_reduce" in response:
            summary = response["map_reduce"]
            response["map_reduce"] = {**summary, "reduce_goal": _clip_json(summary.get("reduce_goal"), 1000)}

    def drop_check_details() -> None:
        for entry in entries:
            if entry.get("executed_checks"):
                entry["executed_checks"] = [
                    {k: v for k, v in check.items() if k not in ("tool", "note")}
                    for check in entry["executed_checks"]
                ]

    steps: tuple[Callable[[], None], ...] = (
        lambda: None, shrink_published, shrink_checks, omit_artifacts, shorten_texts, drop_check_details,
    )
    for step in steps:
        step()
        if search(_MIN_RESULT_CHARS):
            return response
    search(0)
    return response


class _SubagentGroupsMixin:
    """Запуск субагентов группами и действия manage_subagents над группой."""

    # Предоставляют класс плагина и другие его части:
    _background_subagent_done: Any
    _background_subagent_tasks: Any
    _map_reduce_summary: Any
    _normalize_max_rounds: Any
    _normalize_temperature: Any
    _run_one_subagent: Any
    _subagent_registry: Any
    _subagent_groups: Dict[str, SubagentGroup]
    _subagent_slots: Any
    openai: Any
    t: Any

    def _global_subagent_slots(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        # asyncio.Semaphore привязывается к первому циклу, поэтому на новый цикл заводим новый
        if self._subagent_slots is None or self._subagent_slots[0] is not loop:
            self._subagent_slots = (loop, asyncio.Semaphore(SUBAGENT_GLOBAL_PARALLELISM))
        return self._subagent_slots[1]

    @staticmethod
    def _subagent_request_key(request_context, scope: str, kwargs: Dict[str, Any]) -> Optional[str]:
        # Автономные запуски (cron) повторяют один request_id каждый раз
        if request_context is None or getattr(request_context, "autonomous", False):
            return None
        request_id = (
            getattr(request_context, "request_id", None) or getattr(request_context, "message_id", None)
        )
        if not request_id:
            return None
        args = {
            key: kwargs.get(key)
            for key in (
                "subagents", "shared_context", "max_rounds", "background",
                "map_reduce", "token_budget", "stop_on_error",
            )
        }
        raw = json.dumps([scope, request_id, args], sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def _run_subagent_group(
        self,
        helper,
        subagents: List[Any],
        *,
        request_context,
        kwargs: Dict[str, Any],
        scope: str,
        chat_id: Any,
        user_id: Any,
        session_id: Optional[str],
        shared_context: str,
        parent_max_rounds: int,
        parent_allowed_plugins: List[str],
        map_reduce_contract: Optional[Dict[str, Any]],
        plan_constraints_block: str,
        background: bool,
        token_budget: Optional[int],
        stop_on_error: str,
    ) -> Dict[str, Any]:
        # От поиска повтора до регистрации группы нет await: два одинаковых вызова не разойдутся
        request_key = self._subagent_request_key(request_context, scope, kwargs)
        if request_key is not None:
            for running in self._subagent_groups.values():
                if running.request_key == request_key and running.is_running:
                    if background:
                        return {
                            "success": True,
                            "background": True,
                            "deduplicated": True,
                            "group_id": running.group_id,
                            "status": "running",
                            "counts": running.counts(),
                        }
                    # Отмена этого ожидания чужую группу не затрагивает
                    await running.done.wait()
                    self._raise_if_interrupted(running)
                    return {**self._subagent_group_response(running, map_reduce_contract), "deduplicated": True}

        if getattr(self._subagent_registry, "closed", False):
            return {"success": False, "error": SHUTTING_DOWN_ERROR}
        pending = sum(group.pending_count() for group in self._subagent_groups.values())
        if pending + len(subagents) > MAX_PENDING_SUBAGENTS:
            return {
                "success": False,
                "error": (
                    f"At most {MAX_PENDING_SUBAGENTS} unfinished subagents are allowed "
                    f"({pending} pending, {len(subagents)} requested)"
                ),
            }

        registry = getattr(self, "_subagent_registry", None)
        loop = asyncio.get_running_loop()
        group = SubagentGroup(
            group_id=f"grp_{uuid.uuid4().hex[:12]}",
            scope=scope,
            chat_id=chat_id,
            user_id=user_id,
            session_id=session_id,
            reply_to_message_id=getattr(request_context, "message_id", None),
            origin_request_id=getattr(request_context, "request_id", None),
            request_key=request_key,
            token_budget=token_budget,
            stop_on_error=stop_on_error,
            background=background,
            registry=registry,
        )
        self._set_group_notice(group, request_context, chat_id)
        for position, raw_item in enumerate(subagents):
            item = raw_item if isinstance(raw_item, dict) else {}
            subagent_id = str(item.get("id") or "subagent").strip() or "subagent"
            member = Member(item=item, subagent_id=subagent_id, role=str(item.get("role") or "").strip())
            if registry is not None:
                max_rounds = self._normalize_max_rounds(item.get("max_rounds"), parent_max_rounds)
                member.record = registry.create_run(
                    scope=scope,
                    chat_id=chat_id,
                    user_id=user_id,
                    session_id=session_id,
                    subagent_id=subagent_id,
                    role=member.role,
                    task=str(item.get("task") or "").strip(),
                    background=background,
                    max_rounds=max_rounds,
                    group_id=group.group_id,
                    position=position,
                    status="queued",
                    settings={
                        "item": {k: v for k, v in item.items() if k not in FRAMEWORK_TOOL_ARGS},
                        "shared_context": shared_context,
                        "max_rounds": max_rounds,
                        "temperature": self._normalize_temperature(item.get("temperature")),
                        "model": item.get("model"),
                        "allowed_plugins": item.get("allowed_plugins"),
                        "map_reduce_contract": map_reduce_contract,
                        "plan_constraints_block": plan_constraints_block,
                    },
                )
            group.members.append(member)

        for member in group.members:
            run_id = member.record.run_id if member.record is not None else None
            member.task = loop.create_task(self._run_group_member(
                group,
                member,
                helper,
                member.item,
                shared_context,
                kwargs,
                parent_max_rounds,
                request_context=request_context,
                parent_allowed_plugins=parent_allowed_plugins,
                map_reduce_contract=map_reduce_contract,
                plan_constraints_block=plan_constraints_block,
                run_id=run_id,
                allow_ask_parent=bool(background and run_id is not None),
            ))
            if registry is not None and run_id is not None:
                registry.attach_task(run_id, member.task)
            member.task.add_done_callback(group.member_done)
        group.save()
        self._remember_subagent_group(group)
        tasks = [member.task for member in group.members if member.task is not None]

        if background:
            for task in tasks:
                self._background_subagent_tasks.add(task)
                task.add_done_callback(self._background_subagent_done)
            runs = [
                {"run_id": r.run_id, "id": r.subagent_id, "role": r.role, "status": r.status}
                for member in group.members
                if (r := member.record) is not None
            ]
            return {
                "success": True,
                "background": True,
                "group_id": group.group_id,
                "status": group.status,
                "scheduled": len(group.members),
                "subagents": [member.subagent_id for member in group.members],
                **({"runs": runs} if runs else {}),
                **(
                    {"map_reduce": self._map_reduce_summary(map_reduce_contract, [])}
                    if map_reduce_contract else {}
                ),
            }

        try:
            await group.done.wait()
        except asyncio.CancelledError:
            # Отменён родительский ход: отменяем и дожидаемся все запуски
            group.stop("Subagent cancelled", "parent_cancelled")
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        # CancelledError, родившийся внутри субагента (не через task.cancel), идёт наверх
        if any(task.cancelled() and not task.cancelling() for task in tasks):
            raise asyncio.CancelledError
        self._raise_if_interrupted(group)
        return self._subagent_group_response(group, map_reduce_contract)

    @staticmethod
    def _raise_if_interrupted(group: SubagentGroup) -> None:
        # Бот останавливается: ответ родителю запустил бы новый запрос к модели
        if group.status == "interrupted":
            raise asyncio.CancelledError

    async def _run_group_member(
        self, group: SubagentGroup, member: Member, *args: Any, **kwargs: Any
    ) -> Dict[str, Any]:
        try:
            async with group.semaphore, self._global_subagent_slots():
                if member.record is not None:
                    group.registry.mark_running(member.record.run_id)
                return await self._run_one_subagent(*args, group=group, member=member, **kwargs)
        except Exception as exc:
            group.on_error(exc)
            entry: Dict[str, Any] = {
                "id": member.subagent_id,
                "role": member.role,
                "status": "error",
                "error": str(exc),
            }
            if member.record is not None:
                group.registry.mark_finished(member.record.run_id, status="error", error=str(exc))
                entry["run_id"] = member.record.run_id
            return entry

    def _subagent_group_response(
        self, group: SubagentGroup, map_reduce_contract: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        results = [_member_entry(member) for member in group.members]
        response = {"success": True, **group.view(), "subagents": results}
        if map_reduce_contract:
            response["map_reduce"] = self._map_reduce_summary(map_reduce_contract, results)
        return fit_response(response)

    def _remember_subagent_group(self, group: SubagentGroup) -> None:
        self._subagent_groups[group.group_id] = group
        # Ждущие отправки сообщения остаются: иначе сброс сессии их не заглушит
        finished = [
            gid for gid, g in self._subagent_groups.items()
            if g.done.is_set() and not self._should_notify_group(g)
        ]
        for gid in finished[:-KEPT_FINISHED_GROUPS]:
            del self._subagent_groups[gid]

    def _discard_subagent_groups(self, scope: str) -> None:
        """Забывает группы сессии перед удалением их из базы."""
        for gid, group in list(self._subagent_groups.items()):
            if group.scope != scope:
                continue
            group.discarded = True
            if not group.done.is_set() and group.stopped_reason is None:
                group.stopped_reason = "session_reset"
            del self._subagent_groups[gid]

    def _cancel_subagent_groups(self, *, origin_request_id: str) -> None:
        for group in list(self._subagent_groups.values()):
            if group.origin_request_id == origin_request_id:
                group.stop("Goal run cancelled", "goal_cancelled")

    # --- сообщение о конце фоновой группы ---

    def _set_group_notice(self, group: SubagentGroup, request_context: Any, chat_id: Any) -> None:
        """Решает, писать ли в чат о конце группы; вызывается внутри хода, который её запустил."""
        # Цель, cron и фоновая задача сами присылают итог
        group.notify = group.background and not (
            getattr(request_context, "background", False) or getattr(request_context, "autonomous", False)
        )
        if group.notify and getattr(self.openai, "bot", None) is None:
            logger.warning("Subagent group notice is off, bot is not available group=%s", group.group_id)
            group.notify = False
        group.turn_key = self.openai.turn_state_key(chat_id) if group.notify else None
        group.on_finished = self._on_subagent_group_finished

    @staticmethod
    def _should_notify_group(group: SubagentGroup) -> bool:
        # done снят, если группу возобновили, пока сообщение ждало конца хода
        return (
            group.notify
            and group.done.is_set()
            and not (group.notified or group.discarded or group.parent_read)
            and group.status != "cancelled"
            # interrupted молчит только при остановке бота, а не из-за участника с прошлого запуска
            and not getattr(group.registry, "closed", False)
            and any(m.record is not None and m.record.unacknowledged for m in group.members)
        )

    def _on_subagent_group_finished(self, group: SubagentGroup) -> None:
        if not self._should_notify_group(group):
            return
        # Текст собираем здесь: в контексте колбэка ещё виден язык пользователя.
        # Задаче нужен пустой контекст, иначе она сочтёт замок хода уже своим.
        task = asyncio.get_running_loop().create_task(
            self._send_group_notice(group, self._group_notice_text(group), group.finished_at),
            context=contextvars.Context(),
        )
        self._background_subagent_tasks.add(task)
        task.add_done_callback(self._background_subagent_tasks.discard)

    def _group_notice_text(self, group: SubagentGroup) -> str:
        counts = group.counts()
        text = self.t(
            "agent_tools_subagents_finished",
            completed=counts.get("completed", 0),
            total=counts["total"],
            failed=counts.get("error", 0),
            cancelled=counts.get("cancelled", 0),
        )
        reason = group.stopped_reason
        if reason is None:
            return text
        if reason.endswith("_token_budget_exhausted"):
            key = "agent_tools_subagents_stop_budget"
        elif reason == "subagent_error":
            key = "agent_tools_subagents_stop_error"
        else:
            key = "agent_tools_subagents_stop_provider"
        return f"{self.t(key)}\n{text}"

    async def _send_group_notice(
        self, group: SubagentGroup, text: str, finished_at: Optional[float]
    ) -> None:
        try:
            # Ждём конца хода родителя: он может успеть прочитать результаты сам
            async with self.openai.session_history_lock(group.turn_key):
                pass
            if not self._should_notify_group(group):
                return
            # Группу продолжили, и она закончилась снова: свежий текст пришлёт следующая задача
            if group.finished_at != finished_at:
                return
            # Отметка до отправки: не больше одного сообщения, без повторов
            group.notified = True
            group.save()
            await self.openai.bot.send_message(
                chat_id=group.chat_id,
                text=text,
                reply_to_message_id=group.reply_to_message_id,
                allow_sending_without_reply=True,
            )
        except Exception:
            # Повторов нет, и вытеснению такая группа больше не мешает
            group.notified = True
            logger.warning("Failed to send subagent group notice group=%s", group.group_id, exc_info=True)

    # --- manage_subagents ---

    async def _subagent_group_view(self, group_id: str, scope: str):
        """(группа в памяти или None, сведения о группе, записи запусков); None — не найдена."""
        registry = self._subagent_registry
        group = self._subagent_groups.get(group_id)
        if group is not None and group.scope == scope:
            records = [
                registry.get_run(member.record.run_id, scope=scope) or member.record
                for member in group.members
                if member.record is not None
            ]
            return group, group.view(), records
        store = registry.store
        resets = registry._scope_resets.get(scope, 0)
        row = await store.fetch_group(group_id, scope) if store is not None else None
        if row is None:
            return None
        rows = await store.fetch_group_runs(group_id, scope)
        # Сессию сбросили, пока читали базу: прочитанное отбрасываем
        if resets != registry._scope_resets.get(scope, 0):
            return None
        registry.restore(rows)
        records = sorted(
            (r for r in registry.list_runs(scope) if r.group_id == group_id), key=lambda r: r.position
        )
        view = {
            "group_id": group_id,
            "status": row["status"],
            "counts": {"total": row["total"], **Counter(r.status for r in records)},
            "tokens_used": row["tokens_used"],
            "token_budget": row["token_budget"],
            "stopped_reason": row["stopped_reason"],
        }
        return None, view, records

    @staticmethod
    def _subagent_run_brief(record: Any) -> Dict[str, Any]:
        brief = {
            "run_id": record.run_id,
            "id": record.subagent_id,
            "role": record.role,
            "status": record.status,
        }
        if record.pending_question is not None:
            brief["pending_question"] = dict(record.pending_question)
        return brief

    def _subagent_group_results(
        self, view: Dict[str, Any], records: List[Any], scope: str, *, ack_stopped: bool
    ) -> Dict[str, Any]:
        finished = [r for r in records if r.is_finished]
        entries = []
        for record in finished:
            entry = record_entry(record)
            for item in entry["published"]:
                if isinstance(item.get("value"), str):
                    item["value"] = _truncate_subagent_text(item["value"], 2000)
            entries.append(entry)
        response = fit_response({"success": True, **view, "subagents": entries})
        for record, entry in zip(finished, response["subagents"], strict=True):
            # Прочитанным считается только отданный целиком; прерванный остановкой wait не читает
            if not entry.get("result_truncated") and (ack_stopped or not record._stopped):
                self._subagent_registry.acknowledge_run(record.run_id, scope=scope)
        return response

    async def _manage_subagent_group(
        self, action: str, group_id: str, scope: str, *, timeout_seconds: int
    ) -> Dict[str, Any]:
        found = await self._subagent_group_view(group_id, scope)
        if found is None:
            return {
                "success": False,
                "action": action,
                "group_id": group_id,
                "error": f"Subagent group '{group_id}' not found",
            }
        group, view, records = found
        if action == "status":
            return {
                "success": True,
                "action": action,
                **view,
                "runs": [self._subagent_run_brief(r) for r in records],
            }
        if action == "result":
            if group is not None and group.done.is_set():
                group.parent_read = True
            return {"action": action, **self._subagent_group_results(view, records, scope, ack_stopped=True)}
        if action == "cancel":
            cancelled = group is not None and group.stop("Cancelled by parent", "user_cancel")
            return {
                "success": True,
                "action": action,
                "group_id": group_id,
                "cancelled": cancelled,
                "already_finished": group is None or group.done.is_set(),
            }
        assert action == "wait"
        if group is not None:
            await self._wait_subagent_group(group, records, timeout_seconds)
            view = group.view()
        if group is None or group.done.is_set():
            if group is not None:
                group.parent_read = True
            return {
                "action": action,
                "finished": True,
                "waiting_input": False,
                "timed_out": False,
                **self._subagent_group_results(view, records, scope, ack_stopped=False),
            }
        questions = [self._subagent_run_brief(r) for r in records if r.status == "waiting_input"]
        return {
            "success": True,
            "action": action,
            "finished": False,
            "waiting_input": bool(questions),
            "timed_out": not questions,
            **view,
            **({"runs": questions} if questions else {}),
        }

    @staticmethod
    async def _wait_subagent_group(group: SubagentGroup, records: List[Any], timeout_seconds: float) -> None:
        """Ждёт конца группы или вопроса любого субагента: иначе тот простоит впустую."""
        deadline = time.monotonic() + timeout_seconds
        while not group.done.is_set() and not any(r.status == "waiting_input" for r in records):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            waiters = [asyncio.create_task(group.done.wait())]
            waiters += [
                asyncio.create_task(r.input_or_finish_event.wait()) for r in records if r.is_active
            ]
            try:
                await asyncio.wait(waiters, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    waiter.cancel()

    async def _list_subagent_groups(self, records: List[Any], scope: str) -> List[Dict[str, Any]]:
        views = []
        for group_id in dict.fromkeys(r.group_id for r in records if r.group_id):
            found = await self._subagent_group_view(group_id, scope)
            if found is not None:
                views.append(found[1])
        return views
