from __future__ import annotations

from typing import Any, Callable
import asyncio
import contextvars
import hashlib
import json
import logging
from contextlib import nullcontext
from dataclasses import dataclass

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
from ..conversation_state import _UNSET
from ..model_utilities import ModelUtilities

logger = logging.getLogger(__name__)

# Фоновый запрос никто не ждёт, поэтому времени у него больше, но зависнуть навсегда он не должен
SUMMARY_BACKGROUND_TIMEOUT_SECONDS = 90.0


@dataclass
class SummaryJob:
    """Резюме начала истории, которое готовится или уже готово в фоне."""

    task: asyncio.Task
    cut: int          # сколько несистемных сообщений заменяет резюме
    fingerprint: str  # отпечаток заменяемой части
    seq: int          # счётчик сообщений на момент снимка


def _fingerprint(messages: list) -> str:
    """Отпечаток по содержимому. Текст ответов инструментов не входит: старые
    ответы сжимаются по ходу работы, их опознаёт tool_call_id.
    """
    items = [
        [
            message.get("role"),
            None if message.get("role") == "tool" else message.get("content"),
            message.get("tool_call_id"),
            [
                [call.get("id"), (call.get("function") or {}).get("name")]
                for call in message.get("tool_calls") or ()
            ],
        ]
        for message in messages
    ]
    encoded = json.dumps(items, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8", "surrogatepass")).hexdigest()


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
    _background_tasks: set
    _closed: bool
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

    async def _summarise_window(
        self, messages_to_summarize: list, *, timeout_seconds: float | None = None,
    ) -> str:
        """Call the cheap summary model on a window of messages.

        Isolated so tests can mock it without spinning up the full LLM client.
        Raises on transport / timeout errors — caller wraps with try/except.
        """
        rendered = self._serialize_messages_for_summary(messages_to_summarize)
        max_tokens = int(self.config.get('summary_max_tokens', 1500) or 1500)
        if timeout_seconds is None:
            try:
                timeout_seconds = float(self.config.get('summary_timeout_seconds', 45.0))
            except (TypeError, ValueError):
                timeout_seconds = 45.0
        return await ModelUtilities(self).summarize_window(
            messages=[
                {"role": "system", "content": self.SUMMARY_WINDOW_PROMPT},
                {"role": "user", "content": rendered},
            ],
            timeout_seconds=timeout_seconds,
            temperature=0.2,
            max_tokens=max_tokens,
        )

    def _split_for_summary(self, conv: list) -> tuple[list, list, list]:
        """(начальные system-сообщения без старых резюме, старые резюме, остальное)."""
        # Protect leading system messages (assistant_prompt, mode prompt, etc).
        head_end = leading_system_count(conv)
        head = conv[:head_end]
        prior_summaries = [
            m for m in head
            if isinstance(m.get('content'), str)
            and m['content'].startswith(self._PRIOR_SUMMARY_PREFIX)
        ]
        head = [m for m in head if m not in prior_summaries]
        return head, prior_summaries, conv[head_end:]

    def _summary_cut(self, non_system: list) -> int | None:
        """Сколько старых сообщений заменить резюме; None, если заменять нечего."""
        if len(non_system) < 4:
            # Nothing meaningful to summarise.
            return None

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
            return None
        return cut

    def _summary_job_matches(self, conv: list, job: SummaryJob) -> bool:
        _head, prior_summaries, non_system = self._split_for_summary(conv)
        return (
            len(non_system) > job.cut
            and _fingerprint([*prior_summaries, *non_system[:job.cut]]) == job.fingerprint
        )

    def _cap_model_summary(self, summary: str) -> str:
        # Предел запасной обрезки не должен резать резюме модели: ~4 символа на токен
        max_chars = max(
            int(self.config.get('summary_deterministic_max_chars') or 0),
            int(self.config.get('summary_max_tokens', 1500) or 1500) * 4,
        )
        tail_chars_cfg = self.config.get('summary_deterministic_tail_chars')
        tail_chars = 500 if tail_chars_cfg is None else int(tail_chars_cfg)
        return self._cap_text_with_notice(summary, max_chars=max_chars, tail_chars=tail_chars)

    def _with_summary(self, head: list, summary: str, to_keep: list) -> list:
        summary_msg = {"role": "system", "content": self._PRIOR_SUMMARY_PREFIX + summary}
        return [*head, summary_msg, *to_keep]

    def _session_changed(self, state_key, loaded_session) -> bool:
        """Сменилась ли загруженная сессия, пока ждали резюме: тогда историю не трогаем."""
        state = self._get_chat_states().peek(state_key)
        if state is not None and state.session_id == loaded_session:
            return False
        logger.info("Session changed while summarising; history left as is state_key=%s", state_key)
        return True

    def _commit_summary(self, state_key, new_conv: list, *, seq: int | None = None) -> None:
        self.conversations[state_key] = new_conv
        state = self._get_chat_states().get_or_create(state_key)
        state.message_seq = max(state.message_seq, len(new_conv))
        # Для готового резюме пауза отсчитывается от снимка, а не от применения
        self._last_summary_at[state_key] = state.message_seq if seq is None else seq

    async def _apply_prepared_summary(
        self, state_key, session_id: str | None, fits: Callable[[list], bool] | None,
    ) -> bool | None:
        """Применяет фоновое резюме этой сессии, при необходимости дождавшись его.

        True: история заменена или сменилась сессия, дальше делать нечего.
        False: готового резюме нет, нужен обычный запрос. None: ход дождался
        запроса, а тот не удался; второй подряд не делаем.
        """
        state = self._get_chat_states().peek(state_key)
        job = state.summary_jobs.get(session_id) if state is not None else None
        if job is None:
            return False
        if not self._summary_job_matches(state.history, job):
            # Устарело: второй запрос по той же сессии параллельно не нужен
            job.task.cancel()
            del state.summary_jobs[session_id]
            return False
        if not job.task.done():
            logger.info("Waiting for background summary state_key=%s session_id=%s", state_key, session_id)
            loaded_session = state.session_id
            # wait не отменяет задачу при отмене хода и не бросает её ошибку
            await asyncio.wait({job.task})
            if self._session_changed(state_key, loaded_session):
                return True
            if not job.task.cancelled() and job.task.exception() is not None:
                return None
        if job.task.cancelled() or job.task.exception() is not None:
            return False
        conv = state.history
        if not conv or not self._summary_job_matches(conv, job):
            return False
        head, _prior, non_system = self._split_for_summary(conv)
        new_conv = self._with_summary(head, job.task.result(), non_system[job.cut:])
        if fits is not None and not fits(new_conv):
            logger.info("Background summary frees too little state_key=%s", state_key)
            return False
        self._commit_summary(state_key, new_conv, seq=job.seq)
        logger.info(
            "Applied background summary; new length=%s (state_key=%s, session_id=%s)",
            len(new_conv), state_key, session_id,
        )
        return True

    async def _summarize_and_trim(
        self,
        state_key,
        *,
        chat_id: int,
        session_id: str | None,
        memory_user_id: int | None,
        fits: Callable[[list], bool] | None = None,
    ) -> bool:
        """Replace the older half of ``self.conversations[state_key]`` with a
        single summary system message: the one prepared in the background if it
        still matches the history, otherwise a fresh ``_summarise_window`` call.

        Returns True if the conversation was actually trimmed (or the session
        changed while waiting, so it must be left alone), False on any skip
        path (throttle, unresolvable cut, summary failure). Caller applies a
        head-preserve fallback on False.
        """
        if not self.config.get('summary_enabled', True):
            return False

        if not self.conversations.get(state_key):
            return False

        applied = await self._apply_prepared_summary(state_key, session_id, fits)
        if applied is None:
            return False
        if applied:
            return True

        if not self._should_summarize_now(state_key):
            logger.info(
                "Summary throttled for state_key=%s (last=%s, current=%s, min=%s)",
                state_key,
                self._last_summary_at.get(state_key),
                self._current_message_counter(state_key),
                self.config.get('summary_min_messages_between_runs', 6),
            )
            return False

        # Перечитываем: пока ждали фоновую задачу, историю могли заменить
        state = self._get_chat_states().peek(state_key)
        if state is None or not state.history:
            return False
        _head, prior_summaries, non_system = self._split_for_summary(state.history)
        cut = self._summary_cut(non_system)
        if cut is None:
            return False

        to_summarize = [*prior_summaries, *non_system[:cut]]
        replaced_fingerprint = _fingerprint(to_summarize)
        loaded_session = state.session_id
        summary = ""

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

        if self._session_changed(state_key, loaded_session):
            return True

        if not summary:
            logger.warning("No summary from the model; skipping trim")
            return False

        state = self._get_chat_states().get_or_create(state_key)
        head, prior_summaries, non_system = self._split_for_summary(state.history or [])
        if _fingerprint([*prior_summaries, *non_system[:cut]]) != replaced_fingerprint:
            logger.info("History changed while summarising state_key=%s; skipping trim", state_key)
            return False
        to_keep = non_system[cut:]
        new_conv = self._with_summary(head, self._cap_model_summary(summary), to_keep)
        self._commit_summary(state_key, new_conv)
        logger.info(
            "Summarised %s messages -> 1 summary; kept %s; new length=%s "
            "(chat_id=%s, session_id=%s)",
            len(to_summarize), len(to_keep), len(new_conv),
            chat_id, session_id,
        )
        return True

    def _schedule_background_summary(self, state_key, *, chat_id: int, user_id: int | None) -> None:
        """Готовит резюме заранее, когда история подошла к пределу. Вызывается
        после ответа вне блокировки чата; до запуска задачи нет ни одного await.
        """
        if not self.config.get('summary_enabled', True):
            return
        if not self.config.get('summary_background_enabled', True) or getattr(self, "_closed", False):
            return
        state = self._get_chat_states().peek(state_key)
        if state is None or not state.history or state.compaction_limits is None:
            return
        session_id = state.session_id
        if session_id is _UNSET:
            return
        history = state.history
        model, token_budget = state.compaction_limits
        threshold = float(self.config.get('summary_background_threshold', 0.8))
        if (
            count_conversational_messages(history) < threshold * self.config['max_history_size']
            and self._count_history_tokens(history, model) < threshold * token_budget
        ):
            return
        if not self._should_summarize_now(state_key):
            return
        _head, prior_summaries, non_system = self._split_for_summary(history)
        cut = self._summary_cut(non_system)
        if cut is None:
            return

        counter = self._current_message_counter(state_key)
        # После ошибки не повторяем запрос на каждом ходу, даже если история изменилась
        failed_at = state.summary_failures.get(session_id)
        if failed_at is not None and counter - failed_at < int(
            self.config.get('summary_min_messages_between_runs', 6)
        ):
            return
        old = state.summary_jobs.get(session_id)
        if old is not None:
            if self._summary_job_matches(history, old) and (
                not old.task.done() or (not old.task.cancelled() and old.task.exception() is None)
            ):
                return  # уже идёт или готово
            old.task.cancel()

        # Копии: словари сообщений общие с историей
        replaced = [dict(m) for m in [*prior_summaries, *non_system[:cut]]]
        # Пустой контекст: статистика хода, trace и бюджет цели в задачу не переходят
        task = asyncio.create_task(
            self._prepare_summary(replaced, user_id or chat_id),
            name=f"summary:{chat_id}:{session_id}",
            context=contextvars.Context(),
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

        def _remember_failure(done: asyncio.Task) -> None:
            if done.cancelled() or done.exception() is None:
                return
            state.summary_failures[session_id] = max(state.message_seq, len(state.history or ()))
            logger.error(
                "Background summary failed task=%s error=%s",
                done.get_name(),
                type(done.exception()).__name__,
            )

        task.add_done_callback(_remember_failure)
        state.summary_jobs[session_id] = SummaryJob(task, cut, _fingerprint(replaced), counter)
        logger.info("Preparing background summary chat_id=%s session_id=%s", chat_id, session_id)

    async def _prepare_summary(self, messages: list, user_id: int) -> str:
        scope_fn = getattr(self, "usage_recording_scope", None)
        scope = (
            scope_fn(user_id=user_id, source='utility', suppress=False)
            if callable(scope_fn)
            else nullcontext()
        )
        with scope:
            summary = await self._summarise_window(
                messages, timeout_seconds=SUMMARY_BACKGROUND_TIMEOUT_SECONDS,
            )
        if not summary:
            raise RuntimeError("Background summary is empty")
        return self._cap_model_summary(summary)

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
