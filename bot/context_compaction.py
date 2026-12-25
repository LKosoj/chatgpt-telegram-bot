"""Pure context compaction, deterministic fallback trimming, and token-budget helpers.

Extracted from ``bot/openai_helper.py`` so compaction and token-counting logic can be
tested and maintained independently of ``OpenAIHelper``'s stateful chat orchestration.
"""

from __future__ import annotations

import io
import json
import logging
from typing import Any, Callable

import tiktoken
from PIL import Image

from .chat_response_utils import RAW_TOOL_RESULT_RE, leading_system_count
from .utils import decode_image, log_exception_shape

logger = logging.getLogger(__name__)

SUMMARY_WINDOW_PROMPT = (
    "Ты — компонент памяти ассистента. Получишь фрагмент истории диалога между\n"
    "пользователем и ассистентом. Сожми его в краткую сводку (до 4000 символов).\n\n"
    "Правила:\n"
    "1. ВСЕГДА сохраняй: имя пользователя, локацию, язык, профессию, явные\n"
    "   предпочтения, упомянутые проекты и сущности.\n"
    "2. Сохраняй фактические выводы инструментов (результаты поиска, расчёты),"
    " но без полного текста — только итог.\n"
    "3. Сохраняй состояние текущей задачи: что сделано, что ещё не закончено"
    " и какой следующий шаг согласован.\n"
    "4. Сохраняй явные ограничения и запреты пользователя.\n"
    "5. Сохраняй неудачные попытки и известные причины неудач,"
    " чтобы не повторять их.\n"
    "6. Сохраняй точные пути и ссылки на результаты, итоги их проверки."
    " Если результат не проверен, явно укажи это; не выдавай его за готовый.\n"
    "7. При нехватке места отдавай приоритет состоянию текущей задачи,"
    " ограничениям, неудачным попыткам и результатам с их проверками.\n"
    "8. Не сохраняй: small-talk, повторы, извинения, форматирование.\n"
    "9. Пиши третьим лицом: \"Пользователь сказал...\", \"Ассистент сообщил...\".\n"
    "10. Никаких выдуманных фактов.\n"
    "11. Сохраняй цели пользователя, принятые решения и незавершённые дела.\n"
    "12. Имена файлов, идентификаторы и числа переписывай точно.\n\n"
    "Формат: один абзац, без списков, без markdown."
)

# Tag prefix shared by both summary producers (LLM summary and deterministic
# fallback) so a `[prior_summary]` system message can be told apart from an
# ordinary system prompt regardless of which path created it.
PRIOR_SUMMARY_PREFIX = "[prior_summary]: "

COMPACTED_TOOL_OUTPUT_PREFIX = "[compacted tool output;"
DEFAULT_TOOL_LOOP_COMPACT_THRESHOLD_TOKENS = 28_000
DEFAULT_TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS = 2
DEFAULT_TOOL_LOOP_COMPACT_MIN_CHARS = 1_500
DEFAULT_TOOL_LOOP_COMPACT_PREVIEW_CHARS = 320


def _is_already_compacted_tool_output(content: str) -> bool:
    if content.startswith(COMPACTED_TOOL_OUTPUT_PREFIX):
        return True
    if content.lstrip().startswith("{") and '"compacted_tool_result"' in content:
        try:
            parsed = json.loads(content)
        except (TypeError, ValueError):
            return False
        return isinstance(parsed, dict) and parsed.get("result") == "compacted_tool_result"
    return False


def _format_compacted_tool_output(content: str, *, preview_chars: int) -> str:
    header = f"[compacted tool output; original ~{len(content)} chars]"
    if preview_chars <= 0:
        return header
    preview = content[:preview_chars].strip()
    return f"{header}\n{preview}" if preview else header


def compact_old_tool_outputs(
    messages: list,
    *,
    model: str = "gpt-4o",
    threshold_tokens: int = DEFAULT_TOOL_LOOP_COMPACT_THRESHOLD_TOKENS,
    keep_recent_rounds: int = DEFAULT_TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS,
    min_chars: int = DEFAULT_TOOL_LOOP_COMPACT_MIN_CHARS,
    preview_chars: int = DEFAULT_TOOL_LOOP_COMPACT_PREVIEW_CHARS,
    count_tokens_fn: Callable[[list, str], int] | None = None,
    compact_content_fn: Callable[[dict], str] | None = None,
) -> tuple[int, int]:
    """Compact old large tool outputs in place when their combined token count
    reaches ``threshold_tokens``, keeping the most recent ``keep_recent_rounds``
    contiguous tool-output rounds untouched.

    Returns ``(compacted_count, saved_chars)``.
    """
    if not messages or threshold_tokens <= 0:
        return (0, 0)

    rounds: list[list[int]] = []
    current_round: list[int] = []
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") in ("tool", "function"):
            current_round.append(idx)
        else:
            if current_round:
                rounds.append(current_round)
                current_round = []
    if current_round:
        rounds.append(current_round)

    keep = max(0, keep_recent_rounds)
    if len(rounds) <= keep:
        return (0, 0)

    old_rounds = rounds[:-keep] if keep > 0 else rounds
    old_indices = [idx for grp in old_rounds for idx in grp]
    candidate_indices = [
        idx
        for idx in old_indices
        if isinstance(messages[idx].get("content"), str)
        and len(messages[idx]["content"]) >= min_chars
        and not _is_already_compacted_tool_output(messages[idx]["content"])
    ]
    if not candidate_indices:
        return (0, 0)

    candidate_messages = [messages[idx] for idx in candidate_indices]
    token_counter = count_tokens_fn or count_messages_tokens
    candidate_tokens = token_counter(candidate_messages, model)
    if candidate_tokens < threshold_tokens:
        return (0, 0)

    compacted_count = 0
    saved_chars = 0
    for idx in candidate_indices:
        original = messages[idx]
        old_content = original["content"]
        if compact_content_fn is not None:
            new_content = compact_content_fn(original)
        else:
            new_content = _format_compacted_tool_output(old_content, preview_chars=preview_chars)
        if not isinstance(new_content, str) or len(new_content) >= len(old_content):
            continue
        messages[idx] = {**original, "content": new_content}
        compacted_count += 1
        saved_chars += len(old_content) - len(new_content)

    return (compacted_count, saved_chars)


def _has_meaningful_text(content: Any) -> bool:
    if content is None:
        return False
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    return True
            elif isinstance(item, str) and item.strip():
                return True
        return False
    if not content:
        return False
    return bool(str(content).strip())


def is_conversational_message(msg: Any) -> bool:
    if not isinstance(msg, dict):
        return False
    role = msg.get("role")
    if role == "user":
        content = msg.get("content")
        if isinstance(content, str) and RAW_TOOL_RESULT_RE.match(content):
            return False
        return True
    if role == "assistant":
        if not (msg.get("tool_calls") or msg.get("function_call")):
            return True
        return _has_meaningful_text(msg.get("content"))
    return False


def count_conversational_messages(messages: list | None) -> int:
    if not messages:
        return 0
    return sum(1 for msg in messages if is_conversational_message(msg))


def safe_cut_index(msgs: list, naive_cut: int) -> int:
    """Adjust ``naive_cut`` so it does not slice the middle of an
    assistant/tool_calls -> tool_result chain.

    Returns the adjusted cut index, or 0 if the chain can't be resolved
    within a bounded retry window (caller should then skip summarisation).
    """
    if not msgs or naive_cut <= 0 or naive_cut >= len(msgs):
        return naive_cut if 0 <= naive_cut <= len(msgs) else 0

    cut = naive_cut
    moves = 0
    max_moves = 10

    # Step 1: if cut points to a dangling 'tool' message (its assistant
    # call is in the "to_summarize" half), walk forward past contiguous
    # tool messages so the tool result stays with its caller.
    while cut < len(msgs) and isinstance(msgs[cut], dict) and msgs[cut].get('role') == 'tool':
        cut += 1
        moves += 1
        if moves > max_moves:
            return 0

    # Step 2: if the last message in "to_summarize" is an assistant with
    # tool_calls, every tool_call_id must be closed by a 'tool' message
    # within the "to_keep" half. Shift cut forward until all pending ids
    # are resolved.
    if cut > 0 and isinstance(msgs[cut - 1], dict):
        prev = msgs[cut - 1]
        if prev.get('role') == 'assistant' and prev.get('tool_calls'):
            pending_ids = set()
            for tc in prev.get('tool_calls') or ():
                if isinstance(tc, dict):
                    tid = tc.get('id') or (tc.get('function') or {}).get('id')
                    if tid:
                        pending_ids.add(tid)
            # The naive cut already put this assistant in "to_summarize";
            # consume any pending tool replies that follow.
            while pending_ids and cut < len(msgs) and moves <= max_moves:
                m = msgs[cut]
                if isinstance(m, dict) and m.get('role') == 'tool':
                    tid = m.get('tool_call_id')
                    if tid in pending_ids:
                        pending_ids.discard(tid)
                    cut += 1
                    moves += 1
                    continue
                # A non-tool message before all ids are closed means we
                # can't safely split. Bail.
                return 0
            if pending_ids:
                return 0

    if moves > max_moves:
        return 0
    return cut


def serialize_messages_for_summary(msgs: list) -> str:
    """Render messages as plain text for the summariser prompt.

    Unlike ``str(msg)``, this collapses tool calls / tool results into
    explicit markers so the summariser sees structure without raw dict
    noise.
    """
    lines: list[str] = []
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        role = msg.get('role', 'user')
        content = msg.get('content')
        tool_calls = msg.get('tool_calls') or ()
        if isinstance(content, list):
            # vision/multimodal payload — keep only text parts
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'text':
                    text_parts.append(str(part.get('text', '')))
            content_text = ' '.join(p for p in text_parts if p)
        elif content is None:
            content_text = ''
        else:
            content_text = str(content)
        if role == 'tool':
            name = msg.get('name') or msg.get('tool_call_id') or ''
            lines.append(f"[tool_result {name}] {content_text}".rstrip())
            continue
        if tool_calls:
            names = []
            for tc in tool_calls:
                if isinstance(tc, dict):
                    fn = (tc.get('function') or {}).get('name') or tc.get('name') or ''
                    if fn:
                        names.append(fn)
            marker = f"[tool_call {', '.join(names)}]" if names else "[tool_call]"
            prefix = f"{role}: {content_text}".rstrip()
            lines.append(f"{prefix} {marker}".strip())
            continue
        lines.append(f"{role}: {content_text}".rstrip())
    return "\n".join(lines)


def cap_text_with_notice(rendered: str, *, max_chars: int, tail_chars: int) -> str:
    """Bound arbitrary text to ``max_chars``, keeping a head+tail excerpt
    with a truncation notice in between when it doesn't fit.

    ``len(result) <= max_chars`` holds unconditionally, including when
    ``max_chars`` is too small to fit the notice itself (the notice is
    then hard-truncated) or when ``max_chars <= 0`` (returns "").
    """
    if max_chars <= 0:
        return ""
    if len(rendered) <= max_chars:
        return rendered
    notice = f"…[truncated — {len(rendered)} chars]…"
    if len(notice) >= max_chars:
        return notice[:max_chars]
    budget = max_chars - len(notice)
    tail_chars = max(0, min(tail_chars, budget))
    head_chars = budget - tail_chars
    return rendered[:head_chars] + notice + (rendered[-tail_chars:] if tail_chars else "")


def deterministic_summary_text(messages: list, *, max_chars: int = 4000, tail_chars: int = 500) -> str:
    """Render discarded messages as a bounded head+tail excerpt.

    Used by the head-preserve fallback when the LLM summariser itself
    fails or is throttled: instead of dropping the discarded window
    outright, keep a deterministic (no model call) textual trace of it
    so the conversation retains some memory of what was cut.
    """
    rendered = serialize_messages_for_summary(messages)
    return cap_text_with_notice(rendered, max_chars=max_chars, tail_chars=tail_chars)


def trim_conversation_with_deterministic_summary(
    conv: list,
    *,
    max_history_size: int,
    max_chars: int,
    tail_chars: int,
    model: str | None = None,
    token_budget: int | None = None,
    count_tokens_fn: Callable[[list, str], int] | None = None,
    safe_cut_fn: Callable[[list, int], int] = safe_cut_index,
    prior_summary_prefix: str = PRIOR_SUMMARY_PREFIX,
) -> list:
    """Head-preserve trim of ``conv`` that folds discarded messages into a
    single bounded ``[prior_summary]`` system message.
    """
    if not conv:
        return list(conv)

    head_end = leading_system_count(conv)
    head = conv[:head_end]
    non_system = conv[head_end:]
    if not non_system:
        return list(conv)

    naive_cut = max(0, len(non_system) - max_history_size)
    safe_cut = safe_cut_fn(non_system, naive_cut)

    # Split any earlier [prior_summary] message(s) out of the head so a
    # new summary merges into them rather than piling up alongside.
    plain_head = []
    prior_summary_text = None
    for m in head:
        content = m.get('content') if isinstance(m, dict) else None
        if isinstance(content, str) and content.startswith(prior_summary_prefix):
            piece = content[len(prior_summary_prefix):]
            prior_summary_text = piece if prior_summary_text is None else f"{prior_summary_text}\n{piece}"
        else:
            plain_head.append(m)

    def _build_candidate(cut_idx: int) -> list:
        discarded = non_system[:cut_idx]
        tail = non_system[cut_idx:]
        candidate = list(plain_head)
        if max_chars <= 0:
            # Deterministic summary disabled: behave like the pre-feature
            # bare slice and drop discarded content silently. An already
            # existing summary (from before the setting was turned off) is
            # kept as-is rather than folding new discarded text into it.
            if prior_summary_text is not None:
                candidate.append({"role": "system", "content": prior_summary_prefix + prior_summary_text})
        elif discarded or prior_summary_text is not None:
            new_text = serialize_messages_for_summary(discarded) if discarded else ""
            merged = "\n".join(t for t in (prior_summary_text, new_text) if t)
            text = cap_text_with_notice(merged, max_chars=max_chars, tail_chars=tail_chars)
            candidate.append({"role": "system", "content": prior_summary_prefix + text})
        candidate.extend(tail)
        return candidate

    new_conv = _build_candidate(safe_cut)
    if model is not None and token_budget is not None and token_budget > 0:
        token_counter = count_tokens_fn or count_messages_tokens
        while safe_cut < len(non_system) - 1 and token_counter(new_conv, model) > token_budget:
            next_cut = safe_cut_fn(non_system, safe_cut + 1)
            if next_cut <= safe_cut or next_cut >= len(non_system):
                break
            safe_cut = next_cut
            new_conv = _build_candidate(safe_cut)

    return new_conv


def encoding_for_model_or_default(model: str):
    """Return tiktoken encoding for ``model``, falling back to ``cl100k_base``."""
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def check_request_budget(
    messages: list,
    tools: Any,
    model: str,
    max_tokens: int | None,
    *,
    context_window: int,
    token_count: int,
) -> int:
    """Check that ``messages`` and ``tools`` fit within 95% of ``context_window``.

    Returns the clamped ``max_tokens`` value, or raises ``ValueError`` if fewer
    than 1 token remains.
    """
    encoding = encoding_for_model_or_default(model)
    tool_tokens = len(encoding.encode(json.dumps(tools, ensure_ascii=False))) if tools else 0
    available = int(context_window * 0.95) - token_count - tool_tokens
    if available < 1:
        raise ValueError(
            "Сообщение и доступные инструменты не помещаются в контекст модели. "
            "Сократите запрос или начните новый диалог."
        )
    return min(max_tokens, available) if max_tokens is not None else available


def count_vision_tokens(
    image_bytes: bytes,
    *,
    detail: str = "auto",
    log: logging.Logger | None = None,
) -> int:
    """Counts the number of tokens for interpreting an image."""
    active_logger = log or logger
    try:
        image_file = io.BytesIO(image_bytes)
        with Image.open(image_file) as image:
            w, h = image.size
            if w > h:
                w, h = h, w

            # this computation follows https://platform.openai.com/docs/guides/vision
            # and https://openai.com/pricing#gpt-4-turbo
            base_tokens = 85

            if detail == 'low':
                return base_tokens
            elif detail == 'high' or detail == 'auto':  # assuming worst cost for auto
                f = max(w / 768, h / 2048)
                if f > 1:
                    w, h = int(w / f), int(h / f)
                tw, th = (w + 511) // 512, (h + 511) // 512
                tiles = tw * th
                return base_tokens + tiles * 170
            else:
                raise ValueError(f"Unknown vision_detail parameter: {detail}")
    except Exception as e:
        active_logger.error("Error processing image for token counting error=%s", log_exception_shape(e))
        raise


# https://github.com/openai/openai-cookbook/blob/main/examples/How_to_count_tokens_with_tiktoken.ipynb
def count_messages_tokens(
    messages: list,
    model: str,
    *,
    vision_detail: str = "auto",
    count_vision_fn: Callable[[bytes], int] | None = None,
) -> int:
    """Counts the number of tokens required to send the given messages."""
    encoding = encoding_for_model_or_default(model)

    tokens_per_message = 3
    tokens_per_name = 1
    num_tokens = 0
    for message in messages:
        num_tokens += tokens_per_message
        for key, value in message.items():
            if key == 'content':
                if value is None:
                    continue
                if isinstance(value, str):
                    num_tokens += len(encoding.encode_ordinary(value))
                elif isinstance(value, list):
                    for message1 in value:
                        if not isinstance(message1, dict):
                            num_tokens += len(encoding.encode_ordinary(str(message1)))
                            continue
                        part_type = message1.get('type')
                        if part_type == 'image_url':
                            image = decode_image(message1['image_url']['url'])
                            if count_vision_fn is not None:
                                num_tokens += count_vision_fn(image)
                            else:
                                num_tokens += count_vision_tokens(image, detail=vision_detail)
                        elif part_type == 'text':
                            num_tokens += len(encoding.encode_ordinary(message1.get('text') or ''))
                        else:
                            # Non-standard content part (no 'type', or unknown
                            # part type). Fall back to a JSON-serialised string
                            # rather than raising — counting must not break the
                            # request loop on malformed history.
                            try:
                                num_tokens += len(encoding.encode_ordinary(
                                    json.dumps(message1, ensure_ascii=False)
                                ))
                            except (TypeError, ValueError):
                                num_tokens += len(encoding.encode_ordinary(str(message1)))
                else:
                    num_tokens += len(encoding.encode_ordinary(str(value)))
            elif key == 'tool_calls':
                num_tokens += len(encoding.encode_ordinary(json.dumps(value, ensure_ascii=False)))
            else:
                if value is None:
                    continue
                num_tokens += len(encoding.encode_ordinary(str(value)))
                if key == "name":
                    num_tokens += tokens_per_name
    num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
    return num_tokens
