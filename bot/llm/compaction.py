from __future__ import annotations

from typing import Any
import logging
from contextlib import nullcontext

from ..chat_response_utils import RAW_TOOL_RESULT_RE, leading_system_count
from ..context_compaction import (
    cap_text_with_notice,
    count_conversational_messages,
    deterministic_summary_text,
    is_conversational_message,
    safe_cut_index,
    serialize_messages_for_summary,
    trim_conversation_with_deterministic_summary,
)
from ..model_utilities import ModelUtilities

logger = logging.getLogger(__name__)


def _log_summarization_trigger(
    *,
    chat_id,
    session_id,
    path: str,
    exceeded_max_tokens: bool,
    exceeded_max_history_size: bool,
    token_count: int,
    context_window: int,
    messages: list,
) -> None:
    reason = (
        "both"
        if (exceeded_max_tokens and exceeded_max_history_size)
        else ("tokens" if exceeded_max_tokens else "history_size")
    )
    total_messages = len(messages)
    conversational_messages = count_conversational_messages(messages)
    tool_messages = sum(
        1
        for m in messages
        if isinstance(m, dict)
        and not is_conversational_message(m)
        and (
            m.get("role") in ("tool", "function")
            or (
                m.get("role") == "assistant"
                and bool(m.get("tool_calls") or m.get("function_call"))
            )
            or (
                m.get("role") == "user"
                and isinstance(m.get("content"), str)
                and bool(RAW_TOOL_RESULT_RE.match(m["content"]))
            )
        )
    )
    logger.info(
        "Summarization triggered chat_id=%s session_id=%s path=%s reason=%s "
        "token_count=%d context_window=%d total_messages=%d conversational_messages=%d tool_messages=%d",
        chat_id,
        session_id,
        path,
        reason,
        token_count,
        context_window,
        total_messages,
        conversational_messages,
        tool_messages,
    )


class CompactionMixin:
    """Сжатие истории: сводка от модели и запасная обрезка без модели."""

    # Предоставляют OpenAIHelper и другие его части:
    SUMMARY_WINDOW_PROMPT: Any
    config: dict[str, Any]
    conversations: Any
    _PRIOR_SUMMARY_PREFIX: Any
    _count_history_tokens: Any
    _get_chat_states: Any
    _last_summary_at: Any
    _repair_tool_call_history: Any

    @staticmethod
    def _safe_cut_index(msgs: list, naive_cut: int) -> int:
        return safe_cut_index(msgs, naive_cut)

    @staticmethod
    def _serialize_messages_for_summary(msgs: list) -> str:
        return serialize_messages_for_summary(msgs)

    @staticmethod
    def _cap_text_with_notice(rendered: str, *, max_chars: int, tail_chars: int) -> str:
        return cap_text_with_notice(rendered, max_chars=max_chars, tail_chars=tail_chars)

    @staticmethod
    def _deterministic_summary_text(messages: list, *, max_chars: int = 4000, tail_chars: int = 500) -> str:
        return deterministic_summary_text(messages, max_chars=max_chars, tail_chars=tail_chars)

    def _current_message_counter(self, state_key) -> int:
        state = self._get_chat_states().peek(state_key)
        seq = state.message_seq if state is not None else 0
        conv_len = len(state.history) if (state is not None and state.history is not None) else 0
        return max(seq, conv_len)

    def _should_summarize_now(self, state_key) -> bool:
        """Throttle: skip a fresh summary run if too few messages have been
        appended since the last one.
        """
        try:
            min_between = int(self.config.get('summary_min_messages_between_runs', 6))
        except (TypeError, ValueError):
            min_between = 6
        last = self._last_summary_at.get(state_key)
        if last is None:
            return True
        current = self._current_message_counter(state_key)
        return (current - last) >= min_between

    async def _summarise_window(self, messages_to_summarize: list) -> str:
        """Call the cheap summary model on a window of messages.

        Isolated so tests can mock it without spinning up the full LLM client.
        Raises on transport / timeout errors — caller wraps with try/except.
        """
        rendered = self._serialize_messages_for_summary(messages_to_summarize)
        max_tokens = int(self.config.get('summary_max_tokens', 400) or 400)
        try:
            timeout_seconds = float(self.config.get('summary_timeout_seconds', 20.0))
        except (TypeError, ValueError):
            timeout_seconds = 20.0
        return await ModelUtilities(self).summarize_window(
            messages=[
                {"role": "system", "content": self.SUMMARY_WINDOW_PROMPT},
                {"role": "user", "content": rendered},
            ],
            timeout_seconds=timeout_seconds,
            temperature=0.2,
            max_tokens=max_tokens,
        )

    async def _summarize_and_trim(
        self,
        state_key,
        *,
        chat_id: int,
        session_id: str | None,
        memory_user_id: int | None,
    ) -> bool:
        """Replace the older half of ``self.conversations[state_key]`` with a
        single summary system message produced by ``_summarise_window``.

        Returns True if the conversation was actually trimmed, False on any
        skip path (throttle, unresolvable cut, summary failure). Caller
        applies a head-preserve fallback on False.
        """
        if not self.config.get('summary_enabled', True):
            return False

        conv = self.conversations.get(state_key)
        if not conv:
            return False

        if not self._should_summarize_now(state_key):
            logger.info(
                "Summary throttled for state_key=%s (last=%s, current=%s, min=%s)",
                state_key,
                self._last_summary_at.get(state_key),
                self._current_message_counter(state_key),
                self.config.get('summary_min_messages_between_runs', 6),
            )
            return False

        # Protect leading system messages (assistant_prompt, mode prompt, etc).
        head_end = leading_system_count(conv)
        head = conv[:head_end]
        non_system = conv[head_end:]
        if len(non_system) < 4:
            # Nothing meaningful to summarise.
            return False

        try:
            keep_ratio = float(self.config.get('summary_target_keep_ratio', 0.5))
        except (TypeError, ValueError):
            keep_ratio = 0.5
        keep_ratio = min(max(keep_ratio, 0.1), 0.9)
        naive_cut = max(1, int(len(non_system) * (1.0 - keep_ratio)))
        max_history_size = self.config.get('max_history_size')
        if (
            isinstance(max_history_size, int)
            and not isinstance(max_history_size, bool)
            and max_history_size > 0
        ):
            target_kept_conv = max(1, int(max_history_size * keep_ratio))
            kept_conv = count_conversational_messages(non_system[naive_cut:])
            while kept_conv > target_kept_conv and naive_cut < len(non_system) - 1:
                if is_conversational_message(non_system[naive_cut]):
                    kept_conv -= 1
                naive_cut += 1
        cut = self._safe_cut_index(non_system, naive_cut)
        if cut <= 0 or cut >= len(non_system):
            logger.info(
                "Summary safe-cut returned %s for non_system len=%s; skipping",
                cut, len(non_system),
            )
            return False

        prior_summaries = [
            m for m in head
            if isinstance(m.get('content'), str)
            and m['content'].startswith(self._PRIOR_SUMMARY_PREFIX)
        ]
        head = [m for m in head if m not in prior_summaries]
        to_summarize = [*prior_summaries, *non_system[:cut]]
        to_keep = non_system[cut:]

        try:
            scope_fn = getattr(self, "usage_recording_scope", None)
            scope = (
                scope_fn(user_id=memory_user_id or chat_id, source='utility', suppress=False)
                if callable(scope_fn)
                else nullcontext()
            )
            with scope:
                summary = await self._summarise_window(to_summarize)
        except Exception as exc:
            logger.error(
                "Summary window call failed for state_key=%s error=%s",
                state_key,
                type(exc).__name__,
            )
            return False

        if not summary:
            logger.warning("Summary window returned empty content; skipping trim")
            return False

        max_chars = int(self.config.get('summary_deterministic_max_chars') or 4000)
        tail_chars_cfg = self.config.get('summary_deterministic_tail_chars')
        tail_chars = 500 if tail_chars_cfg is None else int(tail_chars_cfg)
        summary = self._cap_text_with_notice(summary, max_chars=max_chars, tail_chars=tail_chars)
        summary_msg = {"role": "system", "content": self._PRIOR_SUMMARY_PREFIX + summary}
        new_conv = [*head, summary_msg, *to_keep]
        self.conversations[state_key] = new_conv
        new_len = len(new_conv)
        state = self._get_chat_states().get_or_create(state_key)
        state.message_seq = max(state.message_seq, new_len)
        self._last_summary_at[state_key] = state.message_seq
        logger.info(
            "Summarised %s messages -> 1 summary; kept %s; new length=%s "
            "(chat_id=%s, session_id=%s)",
            len(to_summarize), len(to_keep), new_len,
            chat_id, session_id,
        )
        return True

    def _fallback_trim_with_summary(
        self,
        state_key,
        *,
        model: str | None = None,
        token_budget: int | None = None,
    ) -> None:
        """Head-preserve trim fallback used when ``_summarize_and_trim`` returns False."""
        conv = self.conversations.get(state_key) or []
        if not conv:
            return

        state = self._get_chat_states().get_or_create(state_key)
        state.message_seq = max(state.message_seq, len(conv))

        max_chars_cfg = self.config.get('summary_deterministic_max_chars', 4000)
        max_chars = 4000 if max_chars_cfg is None else int(max_chars_cfg)
        tail_chars_cfg = self.config.get('summary_deterministic_tail_chars', 500)
        tail_chars = 500 if tail_chars_cfg is None else int(tail_chars_cfg)

        new_conv = trim_conversation_with_deterministic_summary(
            conv,
            max_history_size=self.config['max_history_size'],
            max_chars=max_chars,
            tail_chars=tail_chars,
            model=model,
            token_budget=token_budget,
            count_tokens_fn=self._count_history_tokens,
            safe_cut_fn=self._safe_cut_index,
            prior_summary_prefix=self._PRIOR_SUMMARY_PREFIX,
        )
        self.conversations[state_key] = new_conv
        self._repair_tool_call_history(state_key)
