"""Linter test: catch new hardcoded plugin-name references in core modules.

The Stage 0-5 migration moved plugin-specific logic out of ``bot/openai_helper.py``,
``bot/telegram_bot.py`` and ``bot/database.py`` into the plugin layer. To keep the
boundary clean going forward, this test counts string-literal references to known
plugin ids in those three files and fails when the count exceeds a documented
allow-list.

Each allowed occurrence has a short note explaining *why* the hardcode is
acceptable (typically: generic UI menu reading, or a documented compromise like
Strategy Z for hindsight_memory). If you add a legitimate new hardcode, bump the
allowed count and add a reason. If a hardcode can be removed, lower the count.
"""

from __future__ import annotations

import re
import ast
import io
import tokenize
from pathlib import Path
from typing import Dict, Tuple

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_FILES = (
    REPO_ROOT / "bot" / "telegram_bot.py",
    REPO_ROOT / "bot" / "openai_helper.py",
    REPO_ROOT / "bot" / "openai_tool_handler.py",
    REPO_ROOT / "bot" / "tool_loop_policies.py",
    REPO_ROOT / "bot" / "database.py",
    REPO_ROOT / "bot" / "skill_script_routing.py",
    # Части telegram_bot.py и openai_helper.py, вынесенные в отдельные модули.
    REPO_ROOT / "bot" / "telegram" / "inline_controller.py",
    REPO_ROOT / "bot" / "telegram" / "media_controller.py",
    REPO_ROOT / "bot" / "telegram" / "side_controller.py",
    REPO_ROOT / "bot" / "telegram" / "turns_controller.py",
    *sorted((REPO_ROOT / "bot" / "llm").glob("*.py")),
)
PLUGIN_IDS = (
    "reminders",
    "hindsight_memory",
    "agent_tools",
)

# Allow-list: (file_relpath, plugin_id) -> (expected_count, reason).
# Counts the number of source lines containing a quoted occurrence of the
# plugin id ("name" or 'name'). Bump or lower deliberately.
ALLOWED: Dict[Tuple[str, str], Tuple[int, str]] = {
    ("bot/telegram_bot.py", "agent_tools"): (
        2,
        "UI: settings menu reader (has_plugin + get_plugin) for skills submenu.",
    ),
    ("bot/telegram/turns_controller.py", "agent_tools"): (
        3,
        "UI: live busy-status plan reader via generic get_plugin('agent_tools') and related log/doc text.",
    ),
    ("bot/tool_loop_policies.py", "agent_tools"): (
        5,
        "Strategy Z delivery contract: DELIVERY_TOOL_NAME ('agent_tools.deliver_to_user') (1) "
        "+ delivery repair prompt instructions mentioning agent_tools.ask_telegram_user (1) "
        "and agent_tools.deliver_to_user (3). Re-plan bookkeeping and dangerous_tools moved "
        "into the owning plugins.",
    ),
    ("bot/openai_helper.py", "hindsight_memory"): (
        1,
        "Strategy Z (4B): helper persists plugin-injected memory marker via plugin.is_hindsight_memory_message; documented compromise.",
    ),
    ("bot/openai_helper.py", "agent_tools"): (
        11,
        "skills_agent first-turn planner gate: 10 read-only/planning entries in INFORMATION_ONLY_TOOLS "
        "(agent_tools.{list_skills,get_skill,get_skill_reference,get_skill_resource,get_skill_status,"
        "list_active_skills,find_installable_skills,ask_telegram_user,cancel_pending_question,manage_plan_tasks}) "
        "+ 1 get_plugin('agent_tools') call in _skills_agent_has_plan. The gate is "
        "intentionally coupled to agent_tools' planner/skills contract.",
    ),
    ("bot/skill_script_routing.py", "agent_tools"): (
        9,
        "Routing module looks up get_plugin('agent_tools') (1), references agent_tools.run_skill_script in "
        "user-facing routing-denied error payloads (7), and references agent_tools.deliver_to_user as the "
        "canonical artifact-delivery path (1); documented Strategy Z compromise.",
    ),
}


def _count_quoted_occurrences(text: str, plugin_id: str) -> int:
    pattern = re.compile(rf"\b{re.escape(plugin_id)}(?:\.|\b)")
    count = 0
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type != tokenize.STRING:
            continue
        try:
            value = ast.literal_eval(token.string)
        except (SyntaxError, ValueError):
            continue
        if isinstance(value, str):
            count += len(pattern.findall(value))
    return count


@pytest.mark.parametrize("plugin_id", PLUGIN_IDS)
def test_no_new_hardcoded_plugin_refs(plugin_id: str) -> None:
    failures = []
    for path in CORE_FILES:
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        actual = _count_quoted_occurrences(text, plugin_id)
        allowed_count, _reason = ALLOWED.get((rel, plugin_id), (0, ""))
        if actual > allowed_count:
            failures.append(
                f"  {rel}: found {actual} hardcoded '{plugin_id}' references, allowed {allowed_count}"
            )
        elif actual < allowed_count:
            failures.append(
                f"  {rel}: found {actual} hardcoded '{plugin_id}' references, "
                f"but allow-list expects {allowed_count} — lower the allow-list entry."
            )
    assert not failures, (
        "Hardcoded plugin-name references diverged from allow-list:\n"
        + "\n".join(failures)
        + "\n\nUpdate ALLOWED in this test if the change is intentional."
    )
