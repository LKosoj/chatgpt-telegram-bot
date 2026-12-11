from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import math
import re
from types import SimpleNamespace
from typing import Any, Literal, cast

from .model_constants import LLMGATEWAY_DECISIONS_MODEL
from .model_utilities import ModelUtilities
from .utils import log_exception_shape

logger = logging.getLogger(__name__)

SteeringAction = Literal["side_question", "side_task", "steer", "queue_next", "interrupt"]
VALID_STEERING_ACTIONS = frozenset({"side_question", "side_task", "steer", "queue_next", "interrupt"})
DEFAULT_STEERING_ROUTER_TIMEOUT_SECONDS = 4.0

_PURE_STOP_WORDS = frozenset(
    {
        "стоп",
        "stop",
        "отмена",
        "cancel",
        "хватит",
        "стой",
        "остановись",
        "останови",
        "прекрати",
        "abort",
        "halt",
        "не надо",
        "отмени",
        "забей",
    }
)

_OUTER_PUNCT_RE = re.compile(r"^[\s.!?,;:…—–\-«»\"'()\[\]{}]+|[\s.!?,;:…—–\-«»\"'()\[\]{}]+$")

_SYSTEM_PROMPT = """\
You classify a user's message that arrived while an AI assistant is actively working on a task.
Return ONLY a JSON object with this exact schema:
{"action": "side_question" | "side_task" | "steer" | "queue_next" | "interrupt", "follow_up": true | false, "reason": "short explanation"}

Actions:
1. "side_question": The user asks a question about progress, reasoning, status, or an unrelated quick question that should be answered immediately without modifying or stopping the active task.
   Examples: "а почему ты выбрал X?", "сколько уже сделано?", "what file are you editing right now?"
2. "side_task": The user asks for separate work that needs tools (checking, searching, running, reading) and should run in parallel right now, without changing or stopping the active task; its result is reported separately. An explicit request to use a subagent is a strong signal.
   Examples: "проверь X с помощью сабагента", "параллельно поищи, есть ли у библиотеки Y async API", "check in a subagent whether the tests pass on main"
3. "steer": The user adds a clarification, constraint, correction, or adjustment that should be factored into the ongoing task without aborting it.
   Examples: "не, давай вот так", "только не трогай тесты", "use JSON instead of YAML", "also include edge cases"
4. "queue_next": The user asks for a separate next task to be done AFTER the current task finishes.
   Examples: "а потом ещё обнови README", "after that, run the linter", "следующим шагом напиши миграцию"
5. "interrupt": The user wants to stop/cancel the current task immediately.
   - Set "follow_up": false if they only want to stop (e.g. "стоп, не нужно это делать").
   - Set "follow_up": true ONLY when action is "interrupt" AND the user cancels the current work to immediately do something else instead (e.g. "стоп, лучше сделай X", "stop, actually write it in Go instead").
   - For all non-"interrupt" actions, "follow_up" MUST be false.

Return strict JSON only, with no markdown fences or extra text.\
"""


# Варианты для Decisions: interrupt с follow_up вынесен в отдельный вариант,
# потому что choice возвращает одно значение без дополнительных полей.
_DECISIONS_CHOICES: dict[str, str] = {
    "side_question": (
        "The user asks about progress, reasoning, status, or a quick unrelated question that can be "
        "answered right away from the conversation, without tools and without changing or stopping "
        "the active task. Examples: \"а почему ты выбрал X?\", \"сколько уже сделано?\"."
    ),
    "side_task": (
        "The user asks for separate work that needs tools (checking, searching, running, reading) "
        "and should run in parallel right now, without changing or stopping the active task; its "
        "result is reported separately. An explicit request to use a subagent is a strong signal. "
        "Examples: \"проверь X с помощью сабагента\", \"параллельно поищи, есть ли у Y async API\"."
    ),
    "steer": (
        "The user adds a clarification, constraint, correction, or adjustment that should be factored "
        "into the ongoing task without aborting it. Examples: \"только не трогай тесты\", "
        "\"use JSON instead of YAML\"."
    ),
    "queue_next": (
        "The user asks for a separate next task to be done AFTER the current task finishes. "
        "Examples: \"а потом ещё обнови README\", \"after that, run the linter\"."
    ),
    "interrupt": (
        "The user only wants to stop or cancel the current task. Example: \"стоп, не нужно это делать\"."
    ),
    "interrupt_redirect": (
        "The user cancels the current task to immediately do something else instead. "
        "Examples: \"стоп, лучше сделай X\", \"stop, actually write it in Go instead\"."
    ),
}

_DECISIONS_INSTRUCTIONS = (
    "Classify the incoming user message that arrived while an AI assistant is actively working on "
    "the current task. Choose exactly one action."
)


@dataclass(frozen=True)
class SteeringDecision:
    action: SteeringAction
    follow_up: bool = False
    reason: str = ""


def _is_pure_stop_command(text: str) -> bool:
    if not text:
        return False
    stripped = _OUTER_PUNCT_RE.sub("", text.strip())
    if not stripped:
        return False
    normalized = " ".join(stripped.split()).lower()
    return normalized in _PURE_STOP_WORDS


def _parse_json_dict(content: str) -> dict[str, Any] | None:
    stripped = content.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except (TypeError, ValueError):
        pass

    decoder = json.JSONDecoder()
    first_dict: dict[str, Any] | None = None
    idx = 0
    while idx < len(content):
        brace = content.find("{", idx)
        if brace == -1:
            break
        try:
            parsed, end = decoder.raw_decode(content, brace)
        except (TypeError, ValueError):
            idx = brace + 1
            continue
        if isinstance(parsed, dict):
            if first_dict is None:
                first_dict = parsed
            if "action" in parsed:
                return parsed
        idx = end
    return first_dict


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return False


def _build_state_text(text: str, current_task_summary: str, recent_tool_activity: str) -> str:
    user_parts = []
    task_summary = (current_task_summary or "").strip()
    if task_summary:
        user_parts.append(f"Current task:\n{task_summary[:600]}")
    tool_activity = (recent_tool_activity or "").strip()
    if tool_activity:
        user_parts.append(f"Recent tool activity:\n{tool_activity[:600]}")
    user_parts.append(f"Incoming user message:\n{text[:1000]}")
    return "\n\n".join(user_parts)


async def _classify_via_decisions(
    *,
    gateway_client: Any,
    state_text: str,
    model: str | None,
    timeout_seconds: float,
) -> SteeringDecision | None:
    """Выбор действия через Decisions; None — Decisions недоступен или ответ непригоден."""
    if gateway_client is None or not getattr(gateway_client, "base_url", ""):
        return None
    if not hasattr(gateway_client, "decisions"):
        return None

    questions = {
        "action": {
            "type": "choice",
            "instructions": _DECISIONS_INSTRUCTIONS,
            "criteria": dict(_DECISIONS_CHOICES),
        }
    }
    try:
        response = await asyncio.wait_for(
            gateway_client.decisions(
                state_text,
                questions,
                model=(model or "").strip() or LLMGATEWAY_DECISIONS_MODEL,
            ),
            timeout=timeout_seconds,
        )
    except Exception as exc:
        logger.warning(
            "Steering decisions call failed; falling back to LLM steering router: %s",
            log_exception_shape(exc),
        )
        return None

    answers = response.get("answers") if isinstance(response, Mapping) else None
    answer = answers.get("action") if isinstance(answers, Mapping) else None
    choice = answer.get("choice") if isinstance(answer, Mapping) else None
    choice = choice.strip().lower() if isinstance(choice, str) else ""
    if choice not in _DECISIONS_CHOICES:
        logger.warning("Steering decisions returned unknown choice=%r", choice)
        return None

    usage = response.get("usage") if isinstance(response, Mapping) else None
    logger.info(
        "Steering decisions selected action=%s confidence=%s cost_rub=%s",
        choice,
        answer.get("confidence") if isinstance(answer, Mapping) else None,
        usage.get("cost_rub") if isinstance(usage, Mapping) else None,
    )
    if choice == "interrupt_redirect":
        return SteeringDecision(action="interrupt", follow_up=True, reason="decisions")
    return SteeringDecision(action=cast(SteeringAction, choice), reason="decisions")


async def classify_mid_run_message(
    *,
    helper: Any,
    user_message: str,
    current_task_summary: str = "",
    recent_tool_activity: str = "",
    enabled: bool = True,
    model: str | None = None,
    timeout_seconds: float = DEFAULT_STEERING_ROUTER_TIMEOUT_SECONDS,
    gateway_client: Any = None,
    decisions_model: str | None = None,
) -> SteeringDecision:
    text = (user_message or "").strip()
    if not text:
        return SteeringDecision(action="steer", reason="empty")
    if not enabled:
        return SteeringDecision(action="steer", reason="disabled")
    if _is_pure_stop_command(text):
        return SteeringDecision(action="interrupt", follow_up=False, reason="stop_keyword")

    try:
        resolved_timeout = float(timeout_seconds)
    except (TypeError, ValueError):
        resolved_timeout = DEFAULT_STEERING_ROUTER_TIMEOUT_SECONDS
    if not math.isfinite(resolved_timeout) or resolved_timeout <= 0:
        resolved_timeout = DEFAULT_STEERING_ROUTER_TIMEOUT_SECONDS

    user_prompt = _build_state_text(text, current_task_summary, recent_tool_activity)

    decision = await _classify_via_decisions(
        gateway_client=gateway_client,
        state_text=user_prompt,
        model=decisions_model,
        timeout_seconds=resolved_timeout,
    )
    if decision is not None:
        return decision

    if helper is None or not hasattr(helper, "chat_completion"):
        return SteeringDecision(action="steer", reason="no_helper")

    resolved_model = (model or "").strip() or None

    utilities_helper = helper
    if resolved_model is None and not isinstance(getattr(helper, "config", None), dict):
        utilities_helper = SimpleNamespace(config={}, chat_completion=helper.chat_completion)

    try:
        content = await ModelUtilities(utilities_helper).classify_json(
            kind="steering_router",
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            timeout_seconds=resolved_timeout,
            model=resolved_model,
            model_fallback_keys=("steering_router_model", "light_model", "model"),
            temperature=0,
            max_tokens=200,
        )
    except Exception as exc:
        logger.warning(
            "Steering router call failed; falling back to steer: %s",
            log_exception_shape(exc),
        )
        return SteeringDecision(action="steer", follow_up=False, reason="fallback")

    if content is None:
        logger.warning("Steering router returned no content; falling back to steer")
        return SteeringDecision(action="steer", follow_up=False, reason="fallback")

    parsed = _parse_json_dict(content)
    if parsed is None:
        logger.warning("Steering router returned invalid JSON; falling back to steer")
        return SteeringDecision(action="steer", follow_up=False, reason="fallback")

    raw_action = parsed.get("action")
    action = raw_action.strip().lower() if isinstance(raw_action, str) else ""
    if action not in VALID_STEERING_ACTIONS:
        logger.warning(
            "Steering router returned invalid action=%r; falling back to steer",
            raw_action,
        )
        return SteeringDecision(action="steer", follow_up=False, reason="fallback")

    follow_up = _parse_bool(parsed.get("follow_up", False)) if action == "interrupt" else False
    raw_reason = parsed.get("reason")
    reason = raw_reason.strip()[:200] if isinstance(raw_reason, str) else ""
    return SteeringDecision(action=cast(SteeringAction, action), follow_up=follow_up, reason=reason)
