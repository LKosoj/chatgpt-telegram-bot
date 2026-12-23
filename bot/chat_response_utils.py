from __future__ import annotations

import logging
import re
from typing import Any

from .i18n import localized_text
from .response_images import extract_response_images, prepare_image_answer, render_image_answer

logger = logging.getLogger(__name__)

EMPTY_MODEL_RESPONSE_ERROR = "Модель вернула пустой ответ"
THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
RAW_TOOL_RESULT_RE = re.compile(r"^Function\s+[\w.\-]+\s+returned:\s*", re.IGNORECASE)

_THINK_OPEN_RE = re.compile(r"^<think(?:(?![A-Za-z0-9_])[^>]*)?>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"^</think(?:(?![A-Za-z0-9_])[^>]*)?>", re.IGNORECASE)
_TAG_IDENT_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_PUA_CITATION_BLOCK_RE = re.compile(r"\ue200[^\ue201]*\ue201")
_PUA_CITATION_UNCLOSED_TAIL_RE = re.compile(
    r"\ue200(?:cite|entity|navlist|filecite|image|product)[\ue202-\ue20fA-Za-z0-9_.:-]*$"
)
_PUA_CITATION_CHAR_RE = re.compile(r"[\ue200-\ue20f]")
_BARE_OPENAI_CITATION_RE = re.compile(
    r"(?<![A-Za-z0-9_])cite(?:turn\d+(?:search|view|news|finance|weather|sports|file|image|video|map|browse|fetch|open|click)\d+)+(?![A-Za-z0-9_])"
)


def strip_pua_citation_markers(text: str) -> str:
    """Remove unresolved OpenAI PUA citation blocks, stray PUA chars, and bare citation tokens."""
    if not text:
        return text
    if _PUA_CITATION_CHAR_RE.search(text):
        text = _PUA_CITATION_BLOCK_RE.sub("", text)
        if "\ue200" in text:
            text = _PUA_CITATION_UNCLOSED_TAIL_RE.sub("", text)
        text = _PUA_CITATION_CHAR_RE.sub("", text)
    if "citeturn" in text:
        text = _BARE_OPENAI_CITATION_RE.sub("", text)
    return text


class StreamingThinkTagFilter:
    """Stateful streaming filter that strips ``<think>...</think>`` and PUA citation blocks across chunks."""

    def __init__(self, *, max_tag_len: int = 256) -> None:
        self._in_think: bool = False
        self._pending: str = ""
        self._pua_pending: str = ""
        self._max_tag_len: int = max_tag_len

    def _is_tag_prefix(self, candidate: str, tag: str) -> bool:
        if ">" in candidate or len(candidate) >= self._max_tag_len:
            return False
        lower = candidate.lower()
        if len(lower) <= len(tag):
            return tag.startswith(lower)
        return lower.startswith(tag) and lower[len(tag)] not in _TAG_IDENT_CHARS

    def _feed_think(self, chunk: str) -> str:
        if not chunk:
            return ""
        buf = self._pending + chunk
        self._pending = ""
        if not self._in_think and "<" not in buf:
            return buf

        out: list[str] = []
        pos = 0
        n = len(buf)
        while pos < n:
            lt = buf.find("<", pos)
            if lt == -1:
                if not self._in_think:
                    out.append(buf[pos:])
                break
            if lt > pos and not self._in_think:
                out.append(buf[pos:lt])
            rest = buf[lt:]
            if self._in_think:
                m = _THINK_CLOSE_RE.match(rest)
                if m is not None:
                    self._in_think = False
                    pos = lt + m.end()
                    continue
                if self._is_tag_prefix(rest, "</think"):
                    self._pending = rest
                    break
                pos = lt + 1
                continue

            m = _THINK_OPEN_RE.match(rest)
            if m is not None:
                self._in_think = True
                pos = lt + m.end()
                continue
            m = _THINK_CLOSE_RE.match(rest)
            if m is not None:
                pos = lt + m.end()
                continue
            if self._is_tag_prefix(rest, "<think") or self._is_tag_prefix(rest, "</think"):
                self._pending = rest
                break
            out.append("<")
            pos = lt + 1
        return "".join(out)

    def _feed_pua(self, text: str) -> str:
        if not text:
            return ""
        buf = self._pua_pending + text
        self._pua_pending = ""
        if not _PUA_CITATION_CHAR_RE.search(buf):
            return buf

        out: list[str] = []
        pos = 0
        n = len(buf)
        while pos < n:
            m = _PUA_CITATION_CHAR_RE.search(buf, pos)
            if m is None:
                out.append(buf[pos:])
                break
            idx = m.start()
            if idx > pos:
                out.append(buf[pos:idx])
            if buf[idx] == "\ue200":
                end = buf.find("\ue201", idx + 1)
                if end != -1:
                    pos = end + 1
                    continue
                rest = buf[idx:]
                if len(rest) < self._max_tag_len:
                    self._pua_pending = rest
                    break
                pos = idx + 1
                continue
            pos = idx + 1
        return "".join(out)

    def _flush_pua(self) -> str:
        if not self._pua_pending:
            return ""
        pending = self._pua_pending
        self._pua_pending = ""
        return strip_pua_citation_markers(pending)

    def feed(self, chunk: str) -> str:
        return self._feed_pua(self._feed_think(chunk))

    def flush(self) -> str:
        if self._in_think:
            self._pending = ""
            think_tail = ""
        else:
            think_tail = self._pending
            self._pending = ""
        return self._feed_pua(think_tail) + self._flush_pua()


def choice_message_text(choice: Any) -> str:
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        return ""
    content = THINK_BLOCK_RE.sub("", content)
    content = THINK_TAG_RE.sub("\n", content)
    content = strip_pua_citation_markers(content)
    content = content.strip()
    if RAW_TOOL_RESULT_RE.match(content):
        return ""
    return content


def required_choice_message_text(choice: Any) -> str:
    content = choice_message_text(choice)
    if content:
        return content
    message = getattr(choice, "message", None)
    tool_calls = getattr(message, "tool_calls", None)
    logger.warning(
        "Model returned empty assistant content; finish_reason=%s tool_call_count=%s",
        getattr(choice, "finish_reason", None),
        len(tool_calls) if tool_calls else 0,
    )
    raise ValueError(EMPTY_MODEL_RESPONSE_ERROR)


def response_has_message_text(response: Any) -> bool:
    return any(choice_message_text(choice) for choice in getattr(response, "choices", []) or [])


def response_total_tokens(response: Any) -> int:
    tokens = getattr(getattr(response, "usage", None), "total_tokens", 0) or 0
    try:
        return int(tokens)
    except (TypeError, ValueError):
        return 0


def response_prompt_completion_tokens(response: Any) -> dict[str, int] | None:
    """Prompt/completion split for one response, or None when unavailable.

    Mirrors response_total_tokens' shape but for the per-direction split
    used by bot.pricing.resolve_chat_cost. An honest None (rather than a
    guessed 0/0) is returned when the response has no usable split.
    """
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    if prompt_tokens is None or completion_tokens is None:
        return None
    try:
        return {"prompt": int(prompt_tokens), "completion": int(completion_tokens)}
    except (TypeError, ValueError):
        return None


def aggregate_usage_split(token_accumulator, usage_accumulator) -> tuple[int, int] | None:
    """Combine a parallel usage_accumulator (list of {'prompt', 'completion'}
    dicts, appended in lockstep with token_accumulator) into a single
    (prompt_tokens, completion_tokens) split.

    Returns None when usage_accumulator does not have an entry for every
    round trip counted in token_accumulator (e.g. one round trip's response
    had no usage split, or a synthetic extra-tokens entry with no response
    at all) -- an incomplete split is reported as unknown rather than
    guessed.
    """
    if not usage_accumulator or not token_accumulator:
        return None
    if len(usage_accumulator) != len(token_accumulator):
        return None
    prompt_total = sum(entry.get("prompt", 0) for entry in usage_accumulator)
    completion_total = sum(entry.get("completion", 0) for entry in usage_accumulator)
    return prompt_total, completion_total


def first_choice_or_raise(response: Any) -> Any:
    choices = getattr(response, "choices", None) or []
    if not choices:
        logger.warning("Model response has no choices")
        raise ValueError(EMPTY_MODEL_RESPONSE_ERROR)
    return choices[0]


LATE_SYSTEM_NOTE_PREFIX = "[Служебная заметка бота, не сообщение пользователя]\n"


def dynamic_insert_index(messages) -> int:
    """Место для меняющейся вставки: перед последним сообщением пользователя или в самом конце."""
    if messages and messages[-1].get("role") == "user":
        return len(messages) - 1
    return len(messages)


def late_system_message(content: str) -> dict[str, Any]:
    """Меняющаяся системная вставка: её содержимое или место отличается от запроса к запросу."""
    return {"role": "system", "content": content, "late": True}


def late_system_messages_as_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Отправить меняющиеся вставки обычными сообщениями.

    Шлюз собирает все system-сообщения в начало запроса, поэтому такая вставка
    даже в самом конце сбрасывала кэш всей переписки.
    """
    return [
        {"role": "user", "content": f"{LATE_SYSTEM_NOTE_PREFIX}{msg['content']}"}
        if isinstance(msg, dict) and msg.get("late") else msg
        for msg in messages
    ]


def leading_system_count(messages: list) -> int:
    """Count the leading contiguous run of ``role == 'system'`` messages.

    Extracted from the identical loop in ``OpenAIHelper._summarize_and_trim``
    and ``OpenAIHelper._fallback_trim_with_summary`` (both protect the
    leading system messages -- assistant_prompt, mode prompt, etc. -- before
    trimming/summarising the rest of the conversation).
    """
    head_end = 0
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "system":
            head_end += 1
        else:
            break
    return head_end


def format_usage_and_plugins_footer(
    *,
    show_usage: bool,
    show_plugins_used: bool,
    bot_language: str,
    total_tokens: int | str,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    plugin_names: tuple[str, ...] = (),
) -> str:
    """Format the optional token-usage and plugins-used footer appended to chat answers."""
    show_plugins = show_plugins_used and len(plugin_names) > 0
    if show_usage:
        footer = (
            "\n\n---\n"
            f"💰 {str(total_tokens)} {localized_text('stats_tokens', bot_language)}"
        )
        if prompt_tokens is not None and completion_tokens is not None:
            footer += (
                f" ({str(prompt_tokens)} {localized_text('prompt', bot_language)},"
                f" {str(completion_tokens)} "
                f"{localized_text('completion', bot_language)})"
            )
        if show_plugins:
            footer += f"\n🔌 {', '.join(plugin_names)}"
        return footer
    if show_plugins:
        return f"\n\n---\n🔌 {', '.join(plugin_names)}"
    return ""


async def finalize_chat_answer(
    helper: Any,
    chat_id: int,
    response: Any,
    *,
    plugins_used: tuple = (),
    token_accumulator: list | None = None,
    session_id: str | None = None,
    user_id: int | None = None,
) -> tuple[str | dict[str, Any], int]:
    """Build the final answer or HTML report and append the text to history.

    Shared tail of ``bot.chat_run.ChatRun.run_non_stream`` and
    ``OpenAIHelper._interpret_image_text_response``: choice numbering when
    ``n_choices > 1``, writing the assistant message via
    ``helper._add_to_history``, and the usage/plugins-used footer. The
    caller owns usage-split bookkeeping and AIRunEnd events.
    """
    choices = response.choices
    multiple = len(choices) > 1 and helper.config["n_choices"] > 1
    answer_parts: list[Any] = []
    history_parts: list[Any] = []
    attachments = {}
    for index, choice in enumerate(choices if multiple else [first_choice_or_raise(response)]):
        content, images = extract_response_images(required_choice_message_text(choice))
        history = content
        if images:
            history, content, files = await prepare_image_answer(
                helper, chat_id, session_id, content, images, user_id=user_id,
            )
            attachments.update(files)
        if not history.strip():
            raise ValueError(EMPTY_MODEL_RESPONSE_ERROR)
        if index == 0:
            await helper._add_to_history(chat_id, role="assistant", content=history, session_id=session_id)
        prefix, suffix = (f"{index + 1}⃣\n", "\n\n") if multiple else ("", "")
        answer_parts.extend((prefix, content, suffix))
        history_parts.extend((prefix, history, suffix))

    bot_language = helper.config["bot_language"]
    show_plugins_used = len(plugins_used) > 0 and helper.config["show_plugins_used"]
    plugin_names = tuple(helper.plugin_manager.get_plugin_source_name(plugin) for plugin in plugins_used)
    total_tokens = sum(token_accumulator or []) or response_total_tokens(response)
    prompt_tokens = None
    completion_tokens = None
    if helper.config["show_usage"]:
        usage_tokens = response_total_tokens(response)
        usage = getattr(response, "usage", None)
        raw_prompt = getattr(usage, "prompt_tokens", None)
        raw_completion = getattr(usage, "completion_tokens", None)
        if total_tokens == usage_tokens and raw_prompt is not None and raw_completion is not None:
            prompt_tokens = raw_prompt
            completion_tokens = raw_completion
    footer = format_usage_and_plugins_footer(
        show_usage=bool(helper.config["show_usage"]),
        show_plugins_used=bool(show_plugins_used),
        bot_language=bot_language,
        total_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        plugin_names=plugin_names,
    )

    answer = "".join(answer_parts) + footer
    if attachments:
        answer = await render_image_answer(helper.config, answer, attachments, "".join(history_parts))
    return answer, total_tokens
