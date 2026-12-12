from __future__ import annotations

import logging
from typing import Any

from .ai_events import AIRetry, AIRunEnd, event_to_log_dict
from .ai_providers.openai_compatible import (
    stream_chunk_has_choice,
    stream_chunk_text_delta,
)
from .chat_response_utils import (
    EMPTY_MODEL_RESPONSE_ERROR,
    StreamingThinkTagFilter,
    aggregate_usage_split,
    finalize_chat_answer,
    format_usage_and_plugins_footer,
    response_has_message_text,
    response_prompt_completion_tokens,
    response_total_tokens,
)
from .i18n import localized_text
from .conversation_state import _UNSET
from .response_images import ResponseImages, prepare_image_answer, render_image_answer
from .session_logger import get_trace
from .utils import is_direct_result

logger = logging.getLogger(__name__)


class ChatRun:
    """Unified run shell for one chat turn (non-stream and stream).

    Routes completions through the provider/event adapter and keeps the tool
    loop on the provider-neutral response boundary.
    """

    def __init__(self, helper: Any):
        self.helper = helper

    def _record(self, event: Any) -> None:
        slog = getattr(self.helper, "session_logger", None)
        if slog is not None and get_trace() is not None:
            slog.record(event_to_log_dict(event))

    def _record_retry(self, message: str, *, stage: str) -> None:
        self._record(AIRetry(
            attempt=1,
            max_attempts=1,
            delay_seconds=0.0,
            message=message,
            data={"stage": stage},
        ))

    async def _retry_after_empty_response(
        self, *, chat_id, user_id, session_id, allowed_plugins, request_context,
        model_to_use, token_accumulator, usage_accumulator, tool_routing=None,
    ) -> tuple[Any | None, tuple]:
        """Retry once with tool specs after an empty model response.

        Returns (response, retry_plugins_used) from _handle_function_call
        when a retry response was available, or (None, ()) if
        _retry_empty_response_with_tools() itself returned nothing -- the
        caller must treat a None first element as "no retry happened" and
        leave its own `response` untouched.
        """
        retry_allowed_plugins = (
            list(tool_routing.active_plugins)
            if tool_routing is not None
            else allowed_plugins
        )
        retry_response = await self.helper._retry_empty_response_with_tools(
            chat_id,
            user_id,
            session_id,
            retry_allowed_plugins,
            model_to_use=model_to_use,
            tool_routing=tool_routing,
        )
        if retry_response is None:
            return None, ()
        return await self.helper._handle_function_call(
            chat_id,
            retry_response,
            allowed_plugins=retry_allowed_plugins,
            user_id=user_id,
            request_context=request_context,
            model_to_use=model_to_use,
            token_accumulator=token_accumulator,
            usage_accumulator=usage_accumulator,
            tool_routing=tool_routing,
        )

    async def run_non_stream(
        self,
        *,
        chat_id: int,
        query: str,
        session_id: str | None,
        user_id: int | None,
        request_context: Any,
        **kwargs: Any,
    ):
        helper = self.helper
        try:
            state_key = helper._chat_state_key(chat_id)
            # Reset per-request skills_agent gate flag so it doesn't persist
            # across user-initiated requests.
            helper._gate_fired.pop(state_key, None)
            plugins_used = ()
            response = await helper._common_get_chat_response(
                chat_id,
                query,
                session_id=session_id,
                user_id=user_id,
                **kwargs,
            )
            token_accumulator = []
            usage_accumulator: list[dict[str, int] | None] = []
            extra_tokens = helper._chat_request_extra_tokens.pop(state_key, 0)
            if extra_tokens:
                token_accumulator.append(extra_tokens)
            store_fn = getattr(helper, "_tool_routing_store", None)
            tool_routing = store_fn().pop(state_key, None) if callable(store_fn) else None

            if helper.config["enable_functions"]:
                plugin_user_id = user_id or chat_id
                allowed_plugins = (
                    list(tool_routing.active_plugins)
                    if tool_routing is not None
                    else await helper.resolve_allowed_plugins(chat_id, session_id, plugin_user_id)
                )
                response, plugins_used = await helper._handle_function_call(
                    chat_id,
                    response,
                    allowed_plugins=allowed_plugins,
                    user_id=user_id,
                    request_context=request_context,
                    model_to_use=helper._chat_request_models.get(state_key),
                    token_accumulator=token_accumulator,
                    usage_accumulator=usage_accumulator,
                    tool_routing=tool_routing,
                )
                if is_direct_result(response):
                    logger.debug("Direct result returned, skipping further processing")
                    persist_fn = getattr(helper, "persist_conversation_for_direct_result", None)
                    if callable(persist_fn):
                        await persist_fn(chat_id, session_id=session_id)
                    self._record(AIRunEnd(reason="direct_result"))
                    helper._chat_request_usage_split[state_key] = aggregate_usage_split(
                        token_accumulator, usage_accumulator,
                    )
                    return response, sum(token_accumulator)
                if plugins_used and not response_has_message_text(response):
                    self._record_retry(
                        "empty response after tool calls; retrying with tool specs",
                        stage="after_tool_calls_with_tools",
                    )
                    retry_response, retry_plugins_used = await self._retry_after_empty_response(
                        chat_id=chat_id,
                        user_id=user_id,
                        session_id=session_id,
                        allowed_plugins=allowed_plugins,
                        request_context=request_context,
                        model_to_use=helper._chat_request_models.get(state_key),
                        token_accumulator=token_accumulator,
                        usage_accumulator=usage_accumulator,
                        tool_routing=tool_routing,
                    )
                    if retry_response is not None:
                        response = retry_response
                        plugins_used += retry_plugins_used
                        if is_direct_result(response):
                            logger.debug("Direct result returned after empty response retry")
                            persist_fn = getattr(helper, "persist_conversation_for_direct_result", None)
                            if callable(persist_fn):
                                await persist_fn(chat_id, session_id=session_id)
                            self._record(AIRunEnd(reason="direct_result_after_retry"))
                            helper._chat_request_usage_split[state_key] = aggregate_usage_split(
                                token_accumulator, usage_accumulator,
                            )
                            return response, sum(token_accumulator)
                    if not response_has_message_text(response):
                        self._record_retry(
                            "empty response after tool retry; retrying for final answer",
                            stage="after_tool_calls_final_answer",
                        )
                        response = await helper._retry_empty_response_after_tools(
                            chat_id,
                            user_id,
                            session_id,
                            model_to_use=helper._chat_request_models.get(state_key),
                        )
                        retry_tokens = response_total_tokens(response)
                        if retry_tokens:
                            token_accumulator.append(retry_tokens)
                        retry_split = response_prompt_completion_tokens(response)
                        if retry_split is not None:
                            usage_accumulator.append(retry_split)
                elif not plugins_used and not response_has_message_text(response):
                    self._record_retry(
                        "empty response before tool calls; retrying with tool specs",
                        stage="before_tool_calls_with_tools",
                    )
                    retry_response, retry_plugins_used = await self._retry_after_empty_response(
                        chat_id=chat_id,
                        user_id=user_id,
                        session_id=session_id,
                        allowed_plugins=allowed_plugins,
                        request_context=request_context,
                        model_to_use=helper._chat_request_models.get(state_key),
                        token_accumulator=token_accumulator,
                        usage_accumulator=usage_accumulator,
                        tool_routing=tool_routing,
                    )
                    if retry_response is not None:
                        response = retry_response
                        plugins_used += retry_plugins_used
                        if is_direct_result(response):
                            logger.debug("Direct result returned after empty response retry")
                            persist_fn = getattr(helper, "persist_conversation_for_direct_result", None)
                            if callable(persist_fn):
                                await persist_fn(chat_id, session_id=session_id)
                            self._record(AIRunEnd(reason="direct_result_after_retry"))
                            helper._chat_request_usage_split[state_key] = aggregate_usage_split(
                                token_accumulator, usage_accumulator,
                            )
                            return response, sum(token_accumulator)
                        if retry_plugins_used and not response_has_message_text(response):
                            self._record_retry(
                                "empty response after retry tool calls; retrying for final answer",
                                stage="after_retry_tool_calls_final_answer",
                            )
                            response = await helper._retry_empty_response_after_tools(
                                chat_id,
                                user_id,
                                session_id,
                                model_to_use=helper._chat_request_models.get(state_key),
                            )
                            retry_tokens = response_total_tokens(response)
                            if retry_tokens:
                                token_accumulator.append(retry_tokens)
                            retry_split = response_prompt_completion_tokens(response)
                            if retry_split is not None:
                                usage_accumulator.append(retry_split)
            else:
                response_tokens = response_total_tokens(response)
                if response_tokens:
                    token_accumulator.append(response_tokens)
                response_split = response_prompt_completion_tokens(response)
                if response_split is not None:
                    usage_accumulator.append(response_split)

            answer, total_tokens = await finalize_chat_answer(
                helper,
                chat_id,
                response,
                plugins_used=plugins_used,
                token_accumulator=token_accumulator,
                session_id=session_id,
                user_id=user_id,
            )
            helper._chat_request_usage_split[state_key] = aggregate_usage_split(
                token_accumulator, usage_accumulator,
            )

            self._record(AIRunEnd(reason="completed"))
            return answer, total_tokens
        except Exception as e:
            state_key = helper._chat_state_key(chat_id)
            helper._chat_request_extra_tokens.pop(state_key, None)
            store_fn = getattr(helper, "_tool_routing_store", None)
            if callable(store_fn):
                store_fn().pop(state_key, None)
            self._record(AIRunEnd(reason="error"))
            logger.error("Error in get_chat_response error=%s", type(e).__name__)
            raise

    @staticmethod
    def _pop_extra_tokens(helper: Any, state_key: Any) -> int:
        state = helper._get_chat_states().peek(state_key)
        if state is None:
            return 0
        value = state.extra_tokens
        state.extra_tokens = 0
        return value

    @staticmethod
    def _set_usage_split(helper: Any, state_key: Any, split: Any) -> None:
        helper._get_chat_states().get_or_create(state_key).usage_split = split

    @staticmethod
    def _finalize_stream_usage(
        helper: Any,
        *,
        state_key: Any,
        chat_id: int,
        model_to_use: str | None,
        extra_tokens: int,
        stream_usage_state: dict[str, Any],
        stream_usage_split: dict[str, int] | None,
        plugins_used: tuple,
        is_direct: bool = False,
    ) -> str:
        rounds = stream_usage_state["rounds"]
        if rounds > 0:
            if plugins_used and not is_direct and rounds < 2:
                ChatRun._set_usage_split(helper, state_key, None)
                return str(extra_tokens + helper._estimate_stream_tokens(chat_id, model_to_use=model_to_use))
            round_tokens = list(stream_usage_state["tokens"])
            round_splits = list(stream_usage_state["splits"])
            all_tokens = [extra_tokens, *round_tokens] if extra_tokens else round_tokens
            if len(round_tokens) == rounds:
                split = (
                    aggregate_usage_split(all_tokens, round_splits)
                    if len(round_splits) == rounds
                    else None
                )
                ChatRun._set_usage_split(helper, state_key, split)
                return str(sum(all_tokens))
            ChatRun._set_usage_split(helper, state_key, None)
            return str(extra_tokens + helper._estimate_stream_tokens(chat_id, model_to_use=model_to_use))

        if stream_usage_split is not None and not plugins_used:
            split_total = stream_usage_split["prompt"] + stream_usage_split["completion"]
            if extra_tokens:
                ChatRun._set_usage_split(helper, state_key, None)
                return str(extra_tokens + split_total)
            ChatRun._set_usage_split(
                helper,
                state_key,
                (
                    stream_usage_split["prompt"],
                    stream_usage_split["completion"],
                ),
            )
            return str(split_total)

        ChatRun._set_usage_split(helper, state_key, None)
        return str(extra_tokens + helper._estimate_stream_tokens(chat_id, model_to_use=model_to_use))

    async def run_stream(
        self,
        chat_id: int,
        query: str,
        *,
        session_id: str | None = None,
        user_id: int | None = None,
        request_id: str | None = None,
        request_context: Any = None,
        mode_prepared: bool = False,
        **kwargs: Any,
    ):
        from .openai_helper import _STREAM_USAGE_ACCUMULATOR

        helper = self.helper
        state_key = helper._chat_state_key(chat_id)
        # Reset per-request skills_agent gate flag so it doesn't persist
        # across user-initiated requests.
        initial_state = helper._get_chat_states().peek(state_key)
        if initial_state is not None:
            initial_state.gate_fired = False
        plugins_used: tuple = ()
        run_end_recorded = False

        if request_id is not None and "request_id" not in kwargs:
            kwargs["request_id"] = request_id

        def _record_run_end_once(reason: str) -> None:
            nonlocal run_end_recorded
            if not run_end_recorded:
                run_end_recorded = True
                self._record(AIRunEnd(reason=reason))

        stream_usage_state: dict[str, Any] = {
            "rounds": 0,
            "tokens": [],
            "splits": [],
        }
        stream_usage_token = _STREAM_USAGE_ACCUMULATOR.set(stream_usage_state)
        response: Any = None
        response_closed = False
        try:
            logger.info("Starting chat response stream for chat_id=%s", chat_id)
            logger.info("Getting chat response from model")
            try:
                response = await helper._common_get_chat_response(
                    chat_id,
                    query,
                    stream=True,
                    session_id=session_id,
                    user_id=user_id,
                    mode_prepared=mode_prepared,
                    **kwargs,
                )
            except Exception as e:
                self._pop_extra_tokens(helper, state_key)
                store_fn = getattr(helper, "_tool_routing_store", None)
                if callable(store_fn):
                    store_fn().pop(state_key, None)
                logger.error("Error getting chat response error=%s", type(e).__name__)
                _record_run_end_once("error")
                yield f"Error: {str(e)}", "0"
                return

            state = helper._get_chat_states().peek(state_key)
            if session_id is None and state is not None and state.session_id is not _UNSET:
                session_id = state.session_id

            model_to_use = state.request_model if state is not None else None
            extra_tokens = self._pop_extra_tokens(helper, state_key)
            store_fn = getattr(helper, "_tool_routing_store", None)
            tool_routing = store_fn().pop(state_key, None) if callable(store_fn) else None
            token_accumulator: list[int] = []
            usage_accumulator: list[dict[str, int] | None] = []
            if helper.config["enable_functions"]:
                try:
                    allowed_plugins = (
                        list(tool_routing.active_plugins)
                        if tool_routing is not None
                        else await helper.resolve_allowed_plugins(chat_id, session_id, user_id)
                    )
                    response, plugins_used = await helper._handle_function_call(
                        chat_id,
                        response,
                        stream=True,
                        allowed_plugins=allowed_plugins,
                        user_id=user_id,
                        request_context=request_context,
                        model_to_use=model_to_use,
                        token_accumulator=token_accumulator,
                        usage_accumulator=usage_accumulator,
                        tool_routing=tool_routing,
                    )
                    if is_direct_result(response):
                        persist_fn = getattr(helper, "persist_conversation_for_direct_result", None)
                        if callable(persist_fn):
                            await persist_fn(chat_id, session_id=session_id)
                        tokens_used = self._finalize_stream_usage(
                            helper,
                            state_key=state_key,
                            chat_id=chat_id,
                            model_to_use=model_to_use,
                            extra_tokens=extra_tokens,
                            stream_usage_state=stream_usage_state,
                            stream_usage_split=None,
                            plugins_used=plugins_used,
                            is_direct=True,
                        )
                        _record_run_end_once("direct_result")
                        yield response, tokens_used
                        return
                except Exception as e:
                    logger.error("Error in function call error=%s", type(e).__name__)
                    _record_run_end_once("error")
                    yield f"Error in function call: {str(e)}", "0"
                    return

            answer = ""
            stream_usage_split = None
            think_filter = StreamingThinkTagFilter()
            images = ResponseImages()

            try:
                async for chunk in response:
                    if is_direct_result(chunk):
                        persist_fn = getattr(helper, "persist_conversation_for_direct_result", None)
                        if callable(persist_fn):
                            await persist_fn(chat_id, session_id=session_id)
                        direct_tokens = self._finalize_stream_usage(
                            helper,
                            state_key=state_key,
                            chat_id=chat_id,
                            model_to_use=model_to_use,
                            extra_tokens=extra_tokens,
                            stream_usage_state=stream_usage_state,
                            stream_usage_split=stream_usage_split,
                            plugins_used=plugins_used,
                            is_direct=True,
                        )
                        _record_run_end_once("direct_result")
                        yield chunk, direct_tokens
                        return
                    # With stream_options={'include_usage': True} the API ends
                    # the stream with a choice-less chunk carrying the real
                    # token counts. Read it before the has-choice filter drops it.
                    chunk_split = response_prompt_completion_tokens(chunk)
                    if chunk_split is not None:
                        stream_usage_split = chunk_split
                    if not stream_chunk_has_choice(chunk):
                        continue
                    content_delta = stream_chunk_text_delta(chunk)
                    if content_delta:
                        visible_delta = images.feed(think_filter.feed(content_delta))
                        if visible_delta or images.preview_suffix:
                            answer += visible_delta
                            yield answer + images.preview_suffix, "not_finished"
            except Exception as e:
                logger.error("Error processing response stream error=%s", type(e).__name__)
                answer += images.feed(think_filter.flush()) + images.finish()
                tokens_used = (
                    extra_tokens + helper._estimate_stream_tokens(chat_id, answer, model_to_use)
                    if answer
                    else None
                )
                self._set_usage_split(helper, state_key, None)
                _record_run_end_once("error")
                notice = localized_text("stream_interrupted", helper.config.get("bot_language", "en"))
                yield (answer + "\n\n" + notice if answer else notice), str(tokens_used or 0)
                return
            finally:
                close_stream = getattr(response, "aclose", None)
                response_closed = True
                if callable(close_stream):
                    await close_stream()

            answer += images.feed(think_filter.flush()) + images.finish()
            plugins_used = getattr(response, "tools_used", plugins_used)
            history, document, attachments = answer, answer, {}
            if images.images:
                history, document, attachments = await prepare_image_answer(
                    helper, chat_id, session_id, answer, images.images, user_id=user_id,
                )
            history = history.strip()
            if not history:
                raise ValueError(EMPTY_MODEL_RESPONSE_ERROR)
            await helper._add_to_history(chat_id, role="assistant", content=history, session_id=session_id)
            tokens_used = self._finalize_stream_usage(
                helper,
                state_key=state_key,
                chat_id=chat_id,
                model_to_use=model_to_use,
                extra_tokens=extra_tokens,
                stream_usage_state=stream_usage_state,
                stream_usage_split=stream_usage_split,
                plugins_used=plugins_used,
            )

            show_plugins_used = len(plugins_used) > 0 and helper.config["show_plugins_used"]
            plugin_names = tuple(helper.plugin_manager.get_plugin_source_name(plugin) for plugin in plugins_used)
            footer = format_usage_and_plugins_footer(
                show_usage=bool(helper.config["show_usage"]),
                show_plugins_used=bool(show_plugins_used),
                bot_language=helper.config["bot_language"],
                total_tokens=tokens_used,
                plugin_names=plugin_names,
            )

            answer = history + footer
            if attachments:
                answer = await render_image_answer(helper.config, document + footer, attachments, history)
            _record_run_end_once("completed")
            yield answer, tokens_used

        except Exception as e:
            self._pop_extra_tokens(helper, helper._chat_state_key(chat_id))
            logger.error("Error in chat response stream error=%s", type(e).__name__)
            if run_end_recorded:
                return
            _record_run_end_once("error")
            yield f"Error generating response: {str(e)}", "0"
        finally:
            if response is not None and not response_closed:
                close_stream = getattr(response, "aclose", None)
                response_closed = True
                if callable(close_stream):
                    try:
                        await close_stream()
                    except Exception as close_exc:
                        logger.warning(
                            "Error closing unconsumed chat response stream error=%s",
                            type(close_exc).__name__,
                        )
            try:
                _STREAM_USAGE_ACCUMULATOR.reset(stream_usage_token)
            except ValueError:
                pass
