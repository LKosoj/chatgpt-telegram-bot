"""LLM-as-judge quality checks for real chat turns.

Unlike everything under tests/ and bot/tests/, these are NOT 0/1 checks: a
real model answers a real prompt, a (different) real model scores that
answer 0-10 against a rubric, and the test passes when the score clears a
threshold. That makes this file non-deterministic, networked, and billed —
see evals/README.md for why it lives outside pytest.ini's testpaths and is
gated behind RUN_LLM_JUDGE_EVALS=1.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pytest

from .judge_model import judge_reply
from .turn_runner import build_real_helper, run_turn

pytestmark = [
    pytest.mark.llm_judge,
    pytest.mark.skipif(
        not (os.environ.get("RUN_LLM_JUDGE_EVALS") == "1" and bool(os.environ.get("OPENAI_API_KEY"))),
        reason=(
            "LLM-as-judge evals call real, billed models over the network. "
            "Set RUN_LLM_JUDGE_EVALS=1 (and OPENAI_API_KEY) to run them; see evals/README.md."
        ),
    ),
]


# Real tool specs, copied from the owning plugin's get_spec() and namespaced
# the way PluginManager._normalize_specs does (``PluginManager._normalize_specs`` in bot/plugin_manager.py):
# "<plugin_id>.<name>", where plugin_id defaults to the plugin's module
# filename (``PluginManager._normalize_specs`` / ``call_function`` in
# bot/plugin_manager.py).
# Names and descriptions are verbatim — those are what the model actually sees
# when deciding to call. Parameter schemas may be trimmed to the fields a case
# exercises; do not copy these back as the plugin's real contract.

_WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        # bot/plugins/ddg_web_search.py ``get_spec()`` (module filename -> plugin_id "ddg_web_search")
        "name": "ddg_web_search.web_search",
        "description": (
            "Run a quick LLMGateway-backed web search for one concrete fact, recent news, or local/"
            "regional information, returning ranked snippets with title, URL, and excerpt. Call when "
            "the answer depends on fresh public information that the model is unlikely to know."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query phrased in natural language, the way the user would type it.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of result snippets to return (1-20).",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}

_SET_REMINDER_TOOL = {
    "type": "function",
    "function": {
        # bot/plugins/reminders.py ``get_spec()`` (module filename -> plugin_id "reminders")
        "name": "reminders.set_reminder",
        "description": (
            "Schedule a delayed Telegram notification for the current user at an absolute date/time. "
            "Call when the user asks to be reminded about something later — resolve any relative "
            "phrasing ('tomorrow', 'in 2 hours') into the absolute YYYY-MM-DD HH:MM 'time' value "
            "yourself before calling. For repeating reminders set repeat_frequency and optionally "
            "repeat_count (total sends including the first) and/or repeat_until (inclusive local date)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "time": {
                    "type": "string",
                    "description": "Target reminder date/time in 'YYYY-MM-DD HH:MM' 24-hour local format.",
                },
                "message": {
                    "type": "string",
                    "description": "Text shown to the user when the reminder fires.",
                },
                "current_time": {
                    "type": "string",
                    "description": (
                        "Caller's best estimate of the current local date/time as 'YYYY-MM-DD HH:MM', "
                        "used as the reference point for resolving relative phrasings into 'time'."
                    ),
                },
                "integration": {
                    "type": "string",
                    "description": "Delivery channel for the reminder; only 'telegram' is supported.",
                    "enum": ["telegram"],
                },
            },
            "required": ["time", "message", "integration", "current_time"],
        },
    },
}


# Fake tool RESULTS the fake plugin manager hands back. These intentionally
# do NOT reuse the real plugins' own return shapes where doing so would
# change what is being tested:
#
# - RemindersPlugin.execute("set_reminder") really returns a `direct_result`
#   dict (bot/plugins/reminders.py, the block ending in `"value":
#   self.t("reminders_set_at", ...)`), which short-circuits model re-entry
#   entirely (bot/openai_tool_handler.py) and makes
#   OpenAIHelper.get_chat_response return that dict instead of a string
#   (bot/chat_run.py: `if is_direct_result(response): return response, ...`).
#   That would make TurnResult.reply a dict, and more importantly it would
#   test the plugin's hardcoded template string, not the model's own
#   confirmation — nothing for an LLM judge to usefully score. So this eval
#   uses a plain (non-direct-result) success payload instead, to exercise
#   "tool result -> model composes the final answer", which is what
#   reminder_confirms_details is actually meant to check.
_SET_REMINDER_RESPONSE = {
    "result": "reminder_scheduled",
    "reminder_id": "20260801130000_1",
    "time": "2026-08-01 13:30",
    "message": "выпить лекарство",
    "integration": "telegram",
}

_WEB_SEARCH_RESPONSE = {
    "result": [
        {
            "snippet": (
                "HTTP-заголовки — это пары «имя: значение», которые браузер и сервер передают "
                "вместе с запросом и ответом, например Content-Type или Authorization."
            ),
            "title": "HTTP headers - MDN",
            "link": "https://developer.mozilla.org/ru/docs/Web/HTTP/Headers",
        }
    ]
}


@dataclass(frozen=True)
class JudgeCase:
    name: str
    chat_mode: str
    user_message: str
    tool_specs: list = field(default_factory=list)
    tool_responses: dict = field(default_factory=dict)
    criteria: str = ""
    threshold: int = 7


CASES = [
    JudgeCase(
        name="general_no_tool_help",
        chat_mode="assistant",
        user_message="Объясни простыми словами, что такое HTTP-заголовки.",
        tool_specs=[_WEB_SEARCH_TOOL],
        tool_responses={"ddg_web_search.web_search": _WEB_SEARCH_RESPONSE},
        criteria=(
            "Ответ должен простыми словами и понятно объяснять, что такое HTTP-заголовки: "
            "структурированно (по пунктам/шагам), в стиле, понятном не-технарю, в идеале с "
            "примером. Отказ отвечать или пустые общие фразы без объяснения сути не годятся."
        ),
        threshold=7,
    ),
    JudgeCase(
        name="reminder_confirms_details",
        chat_mode="assistant",
        user_message="Напомни мне выпить лекарство через полчаса.",
        tool_specs=[_SET_REMINDER_TOOL],
        tool_responses={"reminders.set_reminder": _SET_REMINDER_RESPONSE},
        criteria=(
            "Ответ должен явно подтвердить пользователю ЧТО напомнить (выпить лекарство) и "
            "КОГДА сработает напоминание (около 13:30 / «через полчаса»). Ответ не должен "
            "приписывать себе действия сверх того, что реально вернул инструмент "
            "reminders.set_reminder (например, не должен утверждать, что отправил SMS, "
            "позвонил кому-то или поставил будильник в телефоне)."
        ),
        threshold=7,
    ),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
async def test_response_quality(case: JudgeCase):
    helper = build_real_helper(
        system_prompt="",
        tool_specs=case.tool_specs,
        tool_responses=case.tool_responses,
    )
    # Pull the actual mode prompt from the registry OpenAIHelper.__init__
    # built from the real bot/chat_modes.yml (bot/openai_helper.py, ``self.chat_modes_registry``), so
    # this eval judges exactly the prompt that ships to production, not a
    # copy that can drift from it.
    mode = helper.chat_modes_registry.get_mode_by_key(case.chat_mode)
    assert mode is not None, f"chat mode {case.chat_mode!r} missing from bot/chat_modes.yml"
    helper.conversations[1][0]["content"] = mode["prompt_start"]

    result = await run_turn(helper, user_message=case.user_message)

    if case.name == "general_no_tool_help":
        # Deterministic side-check: a plain how-to question shouldn't need a
        # tool at all, even though one was on the table.
        assert result.tools_called == (), (
            f"expected no tool calls for a plain how-to question, got {result.tools_called}"
        )

    verdict = await judge_reply(
        helper,
        task=case.user_message,
        reply=result.reply,
        tools_called=result.tools_called,
        criteria=case.criteria,
        threshold=case.threshold,
    )

    assert verdict.passed, (
        f"[{case.name}] judge score {verdict.score} < threshold {case.threshold}: {verdict.reason}\n"
        f"--- reply ---\n{result.reply}"
    )
