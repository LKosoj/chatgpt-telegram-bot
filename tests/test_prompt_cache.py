"""Начало запроса не должно меняться от вопроса к вопросу, иначе шлюз теряет кэш."""

from types import SimpleNamespace

from bot.ai_providers.openai_compatible import _usage
from bot.chat_response_utils import (
    LATE_SYSTEM_NOTE_PREFIX,
    dynamic_insert_index,
    late_system_message,
    late_system_messages_as_user,
)
from bot.tool_router import ToolRoutingState, keep_previous_tools


def test_late_notes_go_as_user_messages_and_fixed_system_messages_stay():
    messages = [
        {"role": "system", "content": "mode"},
        {"role": "user", "content": "q1"},
        {"role": "system", "content": "summary"},
        late_system_message("catalog"),
        {"role": "user", "content": "q2"},
    ]

    sent = late_system_messages_as_user(messages)

    assert sent[3] == {"role": "user", "content": LATE_SYSTEM_NOTE_PREFIX + "catalog"}
    assert [sent[i] for i in (0, 1, 2, 4)] == [messages[i] for i in (0, 1, 2, 4)]
    assert messages[3]["role"] == "system"
    assert not any("late" in message for message in sent)


def test_dynamic_insert_index_keeps_question_last():
    assert dynamic_insert_index([]) == 0
    assert dynamic_insert_index([{"role": "system"}, {"role": "user"}]) == 1
    assert dynamic_insert_index([{"role": "user"}, {"role": "tool"}]) == 2


def test_usage_reads_cached_tokens():
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=5, total_tokens=105)
    assert _usage(SimpleNamespace(usage=usage)).cached_tokens is None
    usage.prompt_tokens_details = SimpleNamespace(cached_tokens=80)
    assert _usage(SimpleNamespace(usage=usage)).cached_tokens == 80


def _routing(active, allowed, **kwargs):
    return ToolRoutingState(routed=True, active_plugins=active, full_allowed_plugins=allowed, **kwargs)


def test_session_tools_only_grow_and_stay_allowed():
    previous = _routing(["web", "media"], ["web", "media", "docs"])
    routing = _routing(["docs"], ["web", "docs"])

    keep_previous_tools(routing, previous)

    assert routing.active_plugins == ["docs", "web"]


def test_first_question_and_disabled_routing_are_untouched():
    routing = _routing(["docs"], ["web", "docs"])
    keep_previous_tools(routing, None)
    assert routing.active_plugins == ["docs"]

    off = ToolRoutingState(routed=False, active_plugins=["docs"], full_allowed_plugins=["docs", "web"])
    keep_previous_tools(off, _routing(["web"], ["web"]))
    assert off.active_plugins == ["docs"]
