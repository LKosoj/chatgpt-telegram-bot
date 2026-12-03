import logging
import re
from dataclasses import dataclass

logger = logging.getLogger("bot.plugins.hindsight_memory")

_CONSOLIDATION_BULLET_PATTERN = re.compile(r"^(\s*[-*]\s+)(.*)$")

# Best-effort guard: a DELETE targeting a bullet that carries one of these markers
# degrades to a no-op instead of removing the line. This is NOT a hard guarantee —
# it is a plain substring check on the bullet text, and a model can bypass it by
# rephrasing the fact without one of these markers.
_EXPLICIT_REMEMBER_MARKERS = ("explicitly asked to remember", "запомни")

HINDSIGHT_CONSOLIDATION_PROMPT = """You consolidate one existing long-term memory document for a
Telegram assistant against new events, instead of rewriting it from scratch.
The input is the document as a numbered list of facts (each line is `<n>. <fact>`,
non-bullet lines like headings are shown unnumbered for context) followed by new events.

Output ONLY actions, one per line, in these exact forms:
UPDATE <n>: <revised fact>
DELETE <n>
ADD: <new fact>
If nothing needs changing, output exactly: NONE

Rules:
- Prefer UPDATE over DELETE+ADD when a fact has evolved or two facts should merge
  (UPDATE one, DELETE the other).
- Keep facts atomic: one standalone fact per line.
- DELETE facts that are stale, contradicted by newer facts, or exact/near duplicates.
- NEVER delete or weaken a fact the user explicitly asked to remember.
- Do not reword a fact that is already correct.
- Only reference numbers that appear in the input list."""


def _is_explicit_remember_marked(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _EXPLICIT_REMEMBER_MARKERS)


@dataclass(frozen=True)
class ConsolidationAction:
    """One action parsed from a consolidation-model response."""

    kind: str  # "update" | "delete" | "add"
    index: int | None = None  # 1-based bullet index, for update/delete
    text: str | None = None  # revised/new fact text, for update/add


def parse_consolidation_actions(output: str) -> list[ConsolidationAction]:
    """Parse a consolidation-model response into actions. Lines that are empty,
    ``NONE`` (any case), or don't match one of the three exact forms are
    silently ignored; this never raises."""
    actions: list[ConsolidationAction] = []
    for raw_line in (output or "").split("\n"):
        line = raw_line.strip()
        if not line or re.match(r"(?i)^none$", line):
            continue
        match = re.match(r"(?i)^update\s+(\d+)\s*:\s*(.+)$", line)
        if match:
            actions.append(ConsolidationAction(
                kind="update", index=int(match.group(1)), text=match.group(2).strip(),
            ))
            continue
        match = re.match(r"(?i)^delete\s+(\d+)\s*$", line)
        if match:
            actions.append(ConsolidationAction(kind="delete", index=int(match.group(1))))
            continue
        match = re.match(r"(?i)^add\s*:\s*(.+)$", line)
        if match:
            actions.append(ConsolidationAction(kind="add", text=match.group(1).strip()))
            continue
    return actions


def apply_consolidation_actions(body: str, actions: list[ConsolidationAction]) -> str:
    """Apply parsed actions to *body*. Only lines matching a bullet
    (``^\\s*[-*]\\s+``) are numbered/targetable; headings, blank lines, and any
    other non-bullet line pass through verbatim and are not counted. DELETE
    wins over UPDATE on the same index; an out-of-range index is a no-op. An
    empty *actions* list returns *body* unchanged (byte-for-byte)."""
    if not actions:
        return body

    updates: dict[int, str] = {}
    deletes: set[int] = set()
    adds: list[str] = []
    for action in actions:
        if action.kind == "update" and action.index is not None:
            updates[action.index] = action.text or ""
        elif action.kind == "delete" and action.index is not None:
            deletes.add(action.index)
        elif action.kind == "add":
            adds.append(action.text or "")

    out_lines: list[str] = []
    n = 0
    for line in body.split("\n"):
        match = _CONSOLIDATION_BULLET_PATTERN.match(line)
        if not match:
            out_lines.append(line)
            continue
        n += 1
        if n in deletes:
            if _is_explicit_remember_marked(match.group(2)):
                # Protected fact: DELETE degrades to a no-op. This cuts both ways —
                # a bullet that merely mentions a marker word can never be deleted
                # by consolidation, so log it rather than dropping it silently.
                logger.info("Consolidation DELETE %s blocked by remember-marker", n)
                out_lines.append(line)
            continue
        if n in updates:
            out_lines.append(f"{match.group(1)}{updates[n]}")
            continue
        out_lines.append(line)

    for text in adds:
        out_lines.append(f"- {text}")

    return "\n".join(out_lines)


def _render_numbered_bullets(body: str) -> str:
    """Number bullet lines in *body* (same detection as
    ``apply_consolidation_actions``) for the consolidation prompt; non-bullet
    lines pass through unnumbered so indices line up with what
    ``apply_consolidation_actions`` expects."""
    lines = []
    n = 0
    for line in body.split("\n"):
        match = _CONSOLIDATION_BULLET_PATTERN.match(line)
        if not match:
            lines.append(line)
            continue
        n += 1
        lines.append(f"{n}. {match.group(2)}")
    return "\n".join(lines)
