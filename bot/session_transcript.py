"""Markdown transcript of one session: user text, agent replies, and file links."""

from __future__ import annotations

import re
from typing import Any

from .session_files import safe_session_file_name
from .tool_result import json_dict

# Older sessions stored tool output under either dialogue role.
_TOOL_RESULT_RE = re.compile(r"^Function \S+ returned:")
_DELIVERY_MARKER = "Direct result returned to Telegram handler for delivery."
_LINK_KEYS = ("url", "image_url", "file_url", "href")
_NAME_KEYS = ("filename", "file_name", "name", "alt")


def transcript_download_name(session_name: str | None) -> str:
    stem = safe_session_file_name(session_name, fallback="session")
    if stem.lower().endswith(".md"):
        return stem
    return f"{stem}.md"


def render_session_transcript(
    *,
    session_name: str | None,
    created_at: str | None,
    messages: list,
    files: list,
    user_label: str,
    assistant_label: str,
    files_label: str,
    attachment_label: str,
    created_label: str,
) -> str | None:
    """Full dialogue as Markdown. Tool output is omitted. None when there is nothing to save."""
    turns = _dialogue_turns(messages, attachment_label)
    file_lines = _file_lines(files)
    if not turns and not file_lines:
        return None

    title = _one_line(session_name) or "session"
    lines = [f"# {title}", ""]
    created = _one_line(created_at)
    if created:
        lines.append(created_label.format(created_at=created))
        lines.append("")
    for role, text in turns:
        heading = user_label if role == "user" else assistant_label
        lines.extend((f"## {heading}", "", text, ""))
    if file_lines:
        lines.extend((f"## {files_label}", "", *file_lines, ""))
    return "\n".join(lines).rstrip() + "\n"


def _dialogue_turns(messages: list, attachment_label: str) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    pending = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "tool":
            function = pending.pop(message.get("tool_call_id"), None)
            if isinstance(function, dict):
                turns.extend(_agent_exchange(function, message.get("content")))
            continue
        pending.clear()
        if role == "assistant" and message.get("tool_calls"):
            for call in message["tool_calls"]:
                if isinstance(call, dict) and call.get("id"):
                    pending[call["id"]] = call.get("function")
            continue
        if role not in {"user", "assistant"}:
            continue
        text = _visible_text(message.get("content"), attachment_label).strip()
        if role == "user":
            if text.startswith("Current run artifact manifest:\n"):
                continue
            text = text.partition("\n\nTelegram reply context:\nThe user replied to a file.")[0].rstrip()
            if re.match(r"The user sent \d+ images\.\nImage \d+ instruction: ", text):
                text = re.sub(r"(?m)^Image \d+ instruction: ", "", text.split("\n", 1)[1])
            text = re.sub(r"(?m)^\[image_file_ids?: [^\n]+\]$", lambda _: attachment_label, text)
        if not text or _TOOL_RESULT_RE.match(text):
            continue
        turns.append((role, text))
    return turns


def _agent_exchange(function: dict, content: Any) -> list[tuple[str, str]]:
    name = str(function.get("name")).replace(".", "_")
    if name not in {"agent_tools_deliver_to_user", "agent_tools_ask_telegram_user"}:
        return []
    args = json_dict(function.get("arguments")) or {}
    result = json_dict(content) or {}
    compacted = result.get("result") == "compacted_tool_result"
    if name == "agent_tools_deliver_to_user":
        # A failed attempt can contain a draft that the user never received.
        if result.get("result") != _DELIVERY_MARKER and not (
            compacted and result.get("summary") == f"result: {_DELIVERY_MARKER}"
        ):
            return []
        text = args.get("text") or args.get("blocked_reason")
        return [("assistant", text.strip())] if isinstance(text, str) and text.strip() else []

    question = args.get("question")
    if not isinstance(question, str) or not question.strip():
        return []
    if result.get("status") in {"waiting_for_user_answer", "waiting_for_user_confirmation"}:
        return [("assistant", question.strip())]
    answer = result.get("summary") if compacted else result.get("output")
    prefix = "output: User answered: " if compacted else "User answered: "
    if isinstance(answer, str) and answer.startswith(prefix):
        return [("assistant", question.strip()), ("user", answer[len(prefix):])]
    return []


def _visible_text(content: Any, attachment_label: str) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = [_render_part(part, attachment_label) for part in content]
    return "\n".join(part for part in parts if part)


def _render_part(part: Any, attachment_label: str) -> str:
    if isinstance(part, str):
        return part.strip()
    if not isinstance(part, dict):
        return ""
    if part.get("type") in (None, "text") and "text" in part:
        return str(part.get("text") or "").strip()
    url = _http_url(part)
    name = _part_name(part)
    if url:
        label = name or attachment_label.strip("[]") or "file"
        return f"[{_link_label(label)}]({url})"
    if name:
        return name
    return attachment_label


def _file_lines(files: list) -> list[str]:
    lines = []
    for entry in files:
        if not isinstance(entry, dict):
            continue
        line = _file_markdown(entry)
        if line:
            lines.append(line)
    return lines


def _file_markdown(entry: dict) -> str:
    short_id = _one_line(entry.get("short_id"))
    name = _one_line(entry.get("file_name"))
    label_parts = [part for part in (short_id, name) if part]
    path = entry.get("local_path")
    target = path.strip() if isinstance(path, str) else ""
    if target and any(char in target for char in "\r\n>"):
        target = ""
    if not label_parts and not target:
        return ""
    label = " — ".join(label_parts) or "file"
    if target:
        return f"- [{_link_label(label)}](<{target}>)"
    return f"- {label}"


def _http_url(value: Any, depth: int = 0) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("http://", "https://")):
            return stripped
        return None
    if depth >= 3 or not isinstance(value, dict):
        return None
    for key in _LINK_KEYS:
        found = _http_url(value.get(key), depth + 1)
        if found:
            return found
    return None


def _part_name(part: dict, depth: int = 0) -> str:
    for key in _NAME_KEYS:
        value = part.get(key)
        if isinstance(value, str):
            name = _one_line(value)
            if name and len(name) <= 200:
                return name
    if depth >= 2:
        return ""
    for key in ("file", "image_url"):
        nested = part.get(key)
        if isinstance(nested, dict):
            name = _part_name(nested, depth + 1)
            if name:
                return name
    return ""


def _one_line(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def _link_label(label: str) -> str:
    return _one_line(label).replace("[", "(").replace("]", ")")
