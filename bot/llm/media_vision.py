from __future__ import annotations

import asyncio
import base64
import datetime
import logging
from contextlib import aclosing
from typing import Any

from ..ai_provider import ProviderBadRequestError, ProviderRateLimitError
from ..ai_providers.openai_compatible import stream_chunk_has_choice, stream_chunk_text_delta
from ..chat_response_utils import (
    EMPTY_MODEL_RESPONSE_ERROR,
    StreamingThinkTagFilter,
    aggregate_usage_split,
    choice_message_text as _choice_message_text,
    finalize_chat_answer,
    first_choice_or_raise as _first_choice_or_raise,
    format_usage_and_plugins_footer,
    response_prompt_completion_tokens as _response_prompt_completion_tokens,
    response_total_tokens as _response_total_tokens,
)
from ..context_compaction import count_conversational_messages, count_vision_tokens
from ..conversation_state import _UNSET
from ..i18n import localized_text
from ..media_service import MediaService, cache_is_fresh, extract_option_ids, is_tts_model_id
from ..request_context import RequestContext
from ..response_images import (
    ResponseImages,
    extract_response_images,
    prepare_image_answer,
    render_image_answer,
)
from ..tool_router import inject_subagent_split_hint
from ..user_settings import USER_TTS_MODEL_SETTING, USER_TTS_VOICE_SETTING, get_user_settings
from ..utils import encode_image, escape_markdown, is_direct_result, prepare_vision_image_bytes
from .compaction import _log_summarization_trigger
from .runtime_context import _CHAT_STATE_KEY

logger = logging.getLogger(__name__)

VISION_MAX_ATTEMPTS = 3


class MediaVisionMixin:
    """Картинки, озвучка, распознавание речи и ответы модели по изображениям."""

    # Предоставляют OpenAIHelper и другие его части:
    bot: Any
    chat_completion: Any
    check_chat_request_budget: Any
    config: dict[str, Any]
    conversations: Any
    db: Any
    download_file_as_bytes: Any
    gateway_client: Any
    last_updated: Any
    loaded_conversation_sessions: Any
    persist_conversation_for_direct_result: Any
    reset_chat_history: Any
    _acquire_chat_lock: Any
    _add_to_history: Any
    _chat_state_key: Any
    _context_window: Any
    _count_history_tokens: Any
    _create_chat_response_completion: Any
    _db_call: Any
    _dispatch_before_summarise_reset: Any
    _fallback_trim_with_summary: Any
    _get_chat_states: Any
    _max_age_reached: Any
    _maybe_apply_auto_chat_mode: Any
    _messages_with_language_instruction: Any
    _messages_with_session_files_catalog: Any
    _prepare_turn_tools: Any
    _provider: Any
    _raise_provider_rate_limit_or_bad_request: Any
    _record_run_end: Any
    _schedule_background_summary: Any
    _summarize_and_trim: Any
    _tool_routing_store: Any

    def _get_media_service(self) -> MediaService:
        """Lazily creates and returns this instance's MediaService, safe when
        tests build OpenAIHelper via object.__new__ (bypassing __init__)."""
        service = self.__dict__.get('_media_service')
        if service is None:
            service = MediaService(
                get_provider=lambda: self._provider,
                get_gateway_client=lambda: self.gateway_client,
                get_config=lambda: self.config,
                get_bot=lambda: self.bot,
                log=logger,
            )
            self.__dict__['_media_service'] = service
        return service

    @property
    def _tts_models_cache(self) -> tuple[float, list[str]] | None:
        return self._get_media_service()._tts_models_cache

    @_tts_models_cache.setter
    def _tts_models_cache(self, value: tuple[float, list[str]] | None) -> None:
        self._get_media_service()._tts_models_cache = value

    @property
    def _tts_voices_cache(self) -> dict[str, tuple[float, list[str]]]:
        return self._get_media_service()._tts_voices_cache

    @_tts_voices_cache.setter
    def _tts_voices_cache(self, value: dict[str, tuple[float, list[str]]]) -> None:
        self._get_media_service()._tts_voices_cache = value

    async def generate_image(self, prompt: str) -> tuple[str, str]:
        """Generates an image from the given prompt using DALL·E model."""
        return await self._get_media_service().generate_image(prompt)

    async def raw_generate_image(self, **kwargs):
        """Low-level image-generate call returning the raw SDK response object."""
        return await self._get_media_service().raw_generate_image(**kwargs)

    async def edit_image_bytes(
        self,
        prompt: str,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
    ) -> tuple[str, str]:
        """Edits raw image bytes via the LLMGateway image edit endpoint."""
        return await self._get_media_service().edit_image_bytes(
            prompt, image_bytes, mime_type=mime_type
        )

    async def inspect_image_bytes(
        self,
        image_bytes: bytes,
        question: str,
        *,
        mime_type: str = "image/png",
        detail: str | None = None,
    ) -> str:
        """Stateless vision inspection of raw image bytes without mutating history or acquiring chat locks."""
        prepared_bytes, out_mime = await asyncio.to_thread(
            prepare_vision_image_bytes, image_bytes, mime_type=mime_type
        )
        data_url = f"data:{out_mime};base64,{base64.b64encode(prepared_bytes).decode('ascii')}"
        model = self.config.get("vision_model") or self.config.get("model")
        response = await self.chat_completion(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url,
                                "detail": detail or self.config.get("vision_detail", "auto"),
                            },
                        },
                    ],
                }
            ],
            max_tokens=self.config.get("vision_max_tokens", 1024),
            temperature=0.2,
        )
        choice = _first_choice_or_raise(response)
        text = _choice_message_text(choice)
        if text:
            return text
        raw_content = getattr(getattr(choice, "message", None), "content", None)
        if isinstance(raw_content, list):
            parts: list[str] = []
            for part in raw_content:
                part_text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
                if isinstance(part_text, str) and part_text.strip():
                    parts.append(part_text.strip())
            return "\n".join(parts)
        return ""

    async def record_generated_image_turn(
        self,
        chat_id: int,
        prompt: str,
        short_id: str,
        *,
        session_id: str | None = None,
    ) -> None:
        """Append a concise /image user+assistant turn into the active session history and persist."""
        async with self._acquire_chat_lock(chat_id) as state_key:
            state = self._get_chat_states().get_or_create(state_key)
            loaded_session_id = state.session_id
            session_changed = (
                loaded_session_id is not _UNSET
                and session_id is not None
                and loaded_session_id != session_id
            )
            if state.history is None or self._max_age_reached(state_key) or session_changed:
                saved_context = None
                resolved_session_id = session_id
                if self.db is not None and callable(getattr(self.db, "get_conversation_context_async", None)):
                    saved_context, _, _, _, resolved_session_id = await self._db_call(
                        "get_conversation_context",
                        chat_id,
                        session_id,
                    )
                if saved_context and "messages" in saved_context:
                    state.history = self._messages_without_image_payloads(saved_context["messages"])
                    state.session_id = resolved_session_id
                elif self.db is not None and callable(getattr(self.db, "get_conversation_context_async", None)):
                    await self.reset_chat_history(chat_id, session_id=resolved_session_id)
                    state = self._get_chat_states().get_or_create(state_key)
                    if resolved_session_id is not None:
                        state.session_id = resolved_session_id

            if state.history is None:
                state.history = []
            state.last_updated = datetime.datetime.now()
            state.history.append({"role": "user", "content": f"/image {prompt}"})
            state.history.append(
                {
                    "role": "assistant",
                    "content": f"Generated image {short_id} for prompt: {prompt}",
                }
            )
            state.message_seq += 2
            await self.persist_conversation_for_direct_result(chat_id, session_id=session_id)

    async def edit_telegram_image(self, prompt: str, file_id: str) -> tuple[str, str]:
        """Edits a Telegram image by downloading it and sending it to the LLMGateway image edit endpoint."""
        return await self._get_media_service().edit_telegram_image(
            prompt,
            file_id,
            download_file_fn=self.download_file_as_bytes,
        )

    @staticmethod
    def _cache_is_fresh(cache_entry: tuple[float, list[str]] | None) -> bool:
        return cache_is_fresh(cache_entry)

    @staticmethod
    def _extract_option_ids(payload: Any, preferred_keys: tuple[str, ...]) -> list[str]:
        return extract_option_ids(payload, preferred_keys)

    @staticmethod
    def _is_tts_model_id(model_id: str) -> bool:
        return is_tts_model_id(model_id)

    async def get_available_tts_models(self) -> list[str]:
        return await self._get_media_service().get_available_tts_models()

    async def get_available_tts_voices(self, model: str | None = None) -> list[str]:
        return await self._get_media_service().get_available_tts_voices(model=model)

    def get_user_tts_model(self, user_id: int | None = None) -> str:
        settings = get_user_settings(self.db, user_id)
        model = str(settings.get(USER_TTS_MODEL_SETTING) or "").strip()
        return model or self.config['tts_model']

    async def get_user_tts_model_async(self, user_id: int | None = None) -> str:
        settings = await self._db_call("get_user_settings", user_id) if user_id is not None else {}
        if not isinstance(settings, dict):
            settings = {}
        model = str(settings.get(USER_TTS_MODEL_SETTING) or "").strip()
        return model or self.config['tts_model']

    def get_user_tts_voice(self, user_id: int | None = None) -> str:
        settings = get_user_settings(self.db, user_id)
        voice = str(settings.get(USER_TTS_VOICE_SETTING) or "").strip()
        return voice or str(self.config['tts_voice']).lower()

    async def get_user_tts_voice_async(self, user_id: int | None = None) -> str:
        settings = await self._db_call("get_user_settings", user_id) if user_id is not None else {}
        if not isinstance(settings, dict):
            settings = {}
        voice = str(settings.get(USER_TTS_VOICE_SETTING) or "").strip()
        return voice or str(self.config['tts_voice']).lower()

    async def generate_speech(self, text: str, user_id: int | None = None, *, model: str | None = None) -> tuple[Any, int]:
        """Generates an audio from the given text using TTS model."""
        return await self._get_media_service().generate_speech(
            text,
            model=model,
            resolve_model=lambda: self.get_user_tts_model_async(user_id),
            resolve_voice=lambda: self.get_user_tts_voice_async(user_id),
        )

    async def transcribe(self, filename):
        """Transcribes the audio file using the Whisper model."""
        return await self._get_media_service().transcribe(filename)

    async def _common_get_chat_response_vision(
        self,
        chat_id: int,
        content: list,
        stream=False,
        user_id: int | None = None,
        image_file_id: str | None = None,
        session_id: str | None = None,
    ):
        """
        Request a response from the GPT model.
        :param chat_id: The chat ID
        :param query: The query to send to the model
        :return: The answer from the model and the number of tokens used
        """
        bot_language = self.config['bot_language']
        temperature = self.config['temperature']
        try:
            state_key = self._chat_state_key(chat_id)
            saved_context, parse_mode, temperature, max_tokens_percent, session_id = (
                await self._db_call("get_conversation_context", chat_id, session_id)
            )
            loaded_session_id = self.loaded_conversation_sessions.get(state_key)
            session_changed = state_key in self.loaded_conversation_sessions and loaded_session_id != session_id
            if state_key not in self.conversations or self._max_age_reached(state_key) or session_changed:
                if saved_context and 'messages' in saved_context:
                    self.conversations[state_key] = self._messages_without_image_payloads(saved_context['messages'])
                else:
                    await self.reset_chat_history(chat_id, session_id=session_id)
                self.loaded_conversation_sessions[state_key] = session_id

            await self._restore_saved_response_images(chat_id, session_id, user_id)
            self.last_updated[state_key] = datetime.datetime.now()
            history_content = self._vision_history_content(content, image_file_id=image_file_id)
            await self._maybe_apply_auto_chat_mode(
                chat_id,
                history_content,
                session_id=session_id,
                parse_mode=parse_mode,
                temperature=temperature,
                max_tokens_percent=max_tokens_percent,
                user_id=user_id,
            )
            await self._add_to_history(chat_id, role="user", content=history_content, session_id=session_id)

            # Summarize the chat history if it's too long to avoid excessive token usage
            vision_model = self.config['vision_model']
            token_count = self._count_history_tokens(self.conversations[state_key], vision_model)
            context_window = self._context_window(vision_model)
            exceeded_max_tokens = token_count + self.config['vision_max_tokens'] > context_window
            exceeded_max_history_size = count_conversational_messages(self.conversations[state_key]) > self.config['max_history_size']
            vision_token_budget = max(1, context_window - self.config['vision_max_tokens'])
            self._get_chat_states().get_or_create(state_key).compaction_limits = (vision_model, vision_token_budget)

            if exceeded_max_tokens or exceeded_max_history_size:
                _log_summarization_trigger(
                    chat_id=chat_id,
                    session_id=session_id,
                    path="vision",
                    exceeded_max_tokens=exceeded_max_tokens,
                    exceeded_max_history_size=exceeded_max_history_size,
                    token_count=token_count,
                    context_window=context_window,
                    messages=self.conversations[state_key],
                )
                logger.info(f'Chat history for chat ID {chat_id} is too long. Summarising...')
                # Pre-dispatch: let session-memory subscribers (e.g. Hindsight)
                # snapshot the outgoing vision window before _summarize_and_trim
                # replaces it with a summary, OR before the head-preserve
                # fallback trims it. See the chat-path comment for the
                # throttle-then-fallback rationale.
                await self._dispatch_before_summarise_reset(
                    chat_id=chat_id,
                    user_id=user_id or chat_id,
                    session_id=session_id,
                )
                summarized = False
                try:
                    summarized = await self._summarize_and_trim(
                        state_key,
                        chat_id=chat_id,
                        session_id=session_id,
                        memory_user_id=user_id or chat_id,
                        fits=lambda history: (
                            self._count_history_tokens(history, vision_model) <= vision_token_budget
                            and count_conversational_messages(history) <= self.config['max_history_size']
                        ),
                    )
                except Exception as e:
                    logger.warning(
                        "Error while summarising chat history; falling back to head-preserve trim error=%s",
                        type(e).__name__,
                    )
                    summarized = False
                if not summarized:
                    self._fallback_trim_with_summary(
                        state_key, model=vision_model, token_budget=vision_token_budget
                    )

            vision_state = self._get_chat_states().get_or_create(state_key)
            vision_state.request_model = vision_model
            vision_state.usage_split = None

            message = {'role':'user', 'content':content}
            vision_messages = self._messages_with_language_instruction(self.conversations[state_key][:-1] + [message])
            vision_messages = await self._messages_with_session_files_catalog(vision_messages, session_id)

            common_args = {
                'model': vision_model,
                'messages': vision_messages,
                'temperature': temperature,
                'n': 1, # several choices is not implemented yet
                'max_tokens': self.config['vision_max_tokens'],
                'presence_penalty': self.config['presence_penalty'],
                'frequency_penalty': self.config['frequency_penalty'],
                'stream': stream,
                'extra_headers': { "X-Title": "tgBot" },
            }

            if common_args.get('stream') and self.config.get('stream_include_usage'):
                common_args['stream_options'] = {'include_usage': True}


            if self.config['enable_functions']:
                tools = await self._prepare_turn_tools(
                    chat_id, session_id, user_id or chat_id, vision_model, common_args['messages']
                )
                routing = self._tool_routing_store().get(state_key)
                common_args['messages'] = inject_subagent_split_hint(
                    common_args['messages'], routing
                )
                if tools:
                    common_args['tools'] = tools
                    common_args['tool_choice'] = 'auto'

            common_args['max_tokens'] = self.check_chat_request_budget(
                common_args['messages'], common_args.get('tools'), vision_model, common_args['max_tokens']
            )
            
            return await self._create_chat_response_completion(kind='vision', **common_args)

        except ProviderRateLimitError as e:
            self._raise_provider_rate_limit_or_bad_request(e, bot_language)

        except ProviderBadRequestError as e:
            self._raise_provider_rate_limit_or_bad_request(e, bot_language)

        except Exception as e:
            logger.error("Error in function call handling error=%s", type(e).__name__)
            error_message = escape_markdown(str(e))
            raise Exception(f"⚠️ _{localized_text('error', bot_language)}._ ⚠️\n{error_message}") from e

    @staticmethod
    def _vision_history_content(content: list, image_file_id: str | list[str] | None = None) -> str:
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get('type') == 'text':
                text_parts.append(str(item.get('text', '')))
        text = ' '.join(part.strip() for part in text_parts if part and part.strip())
        if isinstance(image_file_id, list):
            image_ids = [str(file_id) for file_id in image_file_id if file_id]
            image_ref = f"[image_file_ids: {', '.join(image_ids)}]" if image_ids else "[images]"
        else:
            image_ref = f"[image_file_id: {image_file_id}]" if image_file_id else "[image]"
        return f"{text}\n{image_ref}" if text else image_ref

    @classmethod
    def _messages_without_image_payloads(cls, messages: list) -> list:
        sanitized = []
        for message in messages:
            if not isinstance(message, dict):
                sanitized.append(message)
                continue
            message_copy = dict(message)
            if isinstance(message_copy.get("content"), list):
                message_copy["content"] = cls._vision_history_content(message_copy["content"])
            sanitized.append(message_copy)
        return sanitized

    async def _restore_saved_response_images(self, chat_id, session_id, user_id):
        state_key = self._chat_state_key(chat_id)
        messages = self.conversations[state_key]
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            original = message.get("content")
            if not isinstance(original, str):
                continue
            text, images = extract_response_images(original)
            if images:
                text, _, _ = await prepare_image_answer(
                    self, chat_id, session_id, text, images, user_id=user_id,
                )
            if text != original:
                # The next history write persists the reference alongside the new turn.
                messages[index] = {**message, "content": text or "[Изображение]"}

    def _snapshot_chat_state(self, chat_id):
        state_key = self._chat_state_key(chat_id)
        return {
            "has_conversation": state_key in self.conversations,
            "conversation": list(self.conversations.get(state_key, [])),
            "has_last_updated": state_key in self.last_updated,
            "last_updated": self.last_updated.get(state_key),
            "has_loaded_session": state_key in self.loaded_conversation_sessions,
            "loaded_session": self.loaded_conversation_sessions.get(state_key),
        }

    def _restore_chat_state(self, chat_id, snapshot) -> None:
        state_key = self._chat_state_key(chat_id)
        if snapshot["has_conversation"]:
            self.conversations[state_key] = list(snapshot["conversation"])
        else:
            self.conversations.pop(state_key, None)
        if snapshot["has_last_updated"]:
            self.last_updated[state_key] = snapshot["last_updated"]
        else:
            self.last_updated.pop(state_key, None)
        if snapshot["has_loaded_session"]:
            self.loaded_conversation_sessions[state_key] = snapshot["loaded_session"]
        else:
            self.loaded_conversation_sessions.pop(state_key, None)

    def _begin_simple_turn(self, chat_id, conversation_state_key=None):
        """Shared state_key/token setup for interpret_image, interpret_images,
        and interpret_image_stream. Caller acquires its own lock and runs
        `finally: _CHAT_STATE_KEY.reset(token)`.
        """
        state_key = conversation_state_key or self._chat_state_key(chat_id)
        token = _CHAT_STATE_KEY.set(state_key)
        return state_key, token

    async def interpret_image(
        self,
        chat_id,
        fileobj,
        prompt=None,
        user_id=None,
        image_file_id=None,
        session_id=None,
        conversation_state_key=None,
    ):
        """
        Interprets a given PNG image file using the Vision model.
        """
        state_key, token = self._begin_simple_turn(chat_id, conversation_state_key)
        try:
            async with self._hold_chat_lock(state_key):
                result = await self._interpret_image_locked(
                    chat_id,
                    fileobj,
                    prompt,
                    user_id=user_id,
                    image_file_id=image_file_id,
                    session_id=session_id,
                )
            self._schedule_background_summary(state_key, chat_id=chat_id, user_id=user_id)
            return result
        finally:
            _CHAT_STATE_KEY.reset(token)

    async def _interpret_image_locked(self, chat_id, fileobj, prompt, user_id=None, image_file_id=None, session_id=None):
        return await self._interpret_images_locked(
            chat_id,
            [fileobj],
            prompt,
            user_id=user_id,
            image_file_ids=image_file_id,
            session_id=session_id,
        )

    async def interpret_images(
        self,
        chat_id,
        fileobjs,
        prompt=None,
        user_id=None,
        image_file_ids=None,
        session_id=None,
        conversation_state_key=None,
    ):
        state_key, token = self._begin_simple_turn(chat_id, conversation_state_key)
        try:
            async with self._hold_chat_lock(state_key):
                result = await self._interpret_images_locked(
                    chat_id,
                    fileobjs,
                    prompt,
                    user_id=user_id,
                    image_file_ids=image_file_ids,
                    session_id=session_id,
                )
            self._schedule_background_summary(state_key, chat_id=chat_id, user_id=user_id)
            return result
        finally:
            _CHAT_STATE_KEY.reset(token)

    async def _interpret_images_locked(self, chat_id, fileobjs, prompt, user_id=None, image_file_ids=None, session_id=None):
        run_end_recorded = False
        try:
            state_key = self._chat_state_key(chat_id)
            prompt = self.config['vision_prompt'] if prompt is None else prompt
            fileobjs = list(fileobjs or [])
            if not fileobjs:
                raise ValueError("No images provided for vision request")

            content = [{'type': 'text', 'text': prompt}]
            for fileobj in fileobjs:
                image = await asyncio.to_thread(encode_image, fileobj)
                content.append({
                    'type': 'image_url',
                    'image_url': {'url': image, 'detail': self.config['vision_detail']},
                })

            last_error = None
            token_accumulator = []
            usage_accumulator: list[dict[str, int] | None] = []
            for attempt in range(1, VISION_MAX_ATTEMPTS + 1):
                snapshot = self._snapshot_chat_state(chat_id)
                try:
                    response = await self._common_get_chat_response_vision(
                        chat_id,
                        content,
                        user_id=user_id,
                        image_file_id=image_file_ids,
                        session_id=session_id,
                    )
                except Exception as exc:
                    last_error = exc
                    self._chat_request_extra_tokens.pop(state_key, None)
                    self._tool_routing_store().pop(state_key, None)
                else:
                    extra_tokens = self._chat_request_extra_tokens.pop(state_key, 0)
                    tool_routing = self._tool_routing_store().pop(state_key, None)
                    if extra_tokens:
                        token_accumulator.append(extra_tokens)
                    plugins_used = ()
                    if self.config['enable_functions']:
                        allowed_plugins = (
                            list(tool_routing.active_plugins)
                            if tool_routing is not None
                            else await self.resolve_allowed_plugins(chat_id, session_id, user_id or chat_id)
                        )
                        request_context = RequestContext(
                            chat_id=chat_id,
                            user_id=user_id or chat_id,
                            session_id=session_id,
                        )
                        response, plugins_used = await self._handle_function_call(
                            chat_id,
                            response,
                            allowed_plugins=allowed_plugins,
                            user_id=user_id or chat_id,
                            request_context=request_context,
                            model_to_use=self.config['vision_model'],
                            retry_plain_text_tool_intent=True,
                            token_accumulator=token_accumulator,
                            usage_accumulator=usage_accumulator,
                            tool_routing=tool_routing,
                        )
                        if is_direct_result(response):
                            await self.persist_conversation_for_direct_result(chat_id, session_id=session_id)
                            self._get_chat_states().get_or_create(state_key).usage_split = aggregate_usage_split(
                                token_accumulator, usage_accumulator
                            )
                            self._record_run_end("direct_result")
                            run_end_recorded = True
                            return response, sum(token_accumulator)
                    else:
                        response_tokens = _response_total_tokens(response)
                        if response_tokens:
                            token_accumulator.append(response_tokens)
                        response_split = _response_prompt_completion_tokens(response)
                        if response_split is not None:
                            usage_accumulator.append(response_split)
                    try:
                        result = await self._interpret_image_text_response(
                            chat_id,
                            response,
                            plugins_used,
                            token_accumulator=token_accumulator,
                            session_id=session_id,
                            user_id=user_id,
                        )
                        self._get_chat_states().get_or_create(state_key).usage_split = aggregate_usage_split(
                            token_accumulator, usage_accumulator
                        )
                        self._record_run_end("completed")
                        run_end_recorded = True
                        return result
                    except ValueError as exc:
                        last_error = exc
                if attempt < VISION_MAX_ATTEMPTS:
                    logger.warning(
                        "Vision request attempt %s/%s failed for chat_id=%s error=%s",
                        attempt,
                        VISION_MAX_ATTEMPTS,
                        chat_id,
                        type(last_error).__name__ if isinstance(last_error, Exception) else "<no exception>",
                    )
                    self._restore_chat_state(chat_id, snapshot)
            self._chat_request_extra_tokens.pop(state_key, None)
            raise last_error or ValueError(EMPTY_MODEL_RESPONSE_ERROR)
        except Exception:
            if not run_end_recorded:
                self._record_run_end("error")
            raise

    async def _interpret_image_text_response(
        self, chat_id, response, plugins_used=(), token_accumulator=None, session_id=None, user_id=None,
    ):
        return await finalize_chat_answer(
            self,
            chat_id,
            response,
            plugins_used=plugins_used,
            token_accumulator=token_accumulator,
            session_id=session_id,
            user_id=user_id,
        )

    async def interpret_image_stream(
        self,
        chat_id,
        fileobj,
        prompt=None,
        user_id=None,
        image_file_id=None,
        session_id=None,
        conversation_state_key=None,
    ):
        """
        Interprets a given PNG image file using the Vision model.
        """
        state_key, token = self._begin_simple_turn(chat_id, conversation_state_key)
        direct_chunk = None
        try:
            async with self._hold_chat_lock(state_key), aclosing(self._interpret_image_stream_locked(
                chat_id,
                fileobj,
                prompt,
                user_id=user_id,
                image_file_id=image_file_id,
                session_id=session_id,
            )) as chunks:
                async for chunk in chunks:
                    if is_direct_result(chunk[0]):
                        direct_chunk = chunk
                        break
                    yield chunk
            self._schedule_background_summary(state_key, chat_id=chat_id, user_id=user_id)
        finally:
            _CHAT_STATE_KEY.reset(token)
        if direct_chunk is not None:
            yield direct_chunk

    async def _interpret_image_stream_locked(self, chat_id, fileobj, prompt, user_id=None, image_file_id=None, session_id=None):
        run_end_recorded = False

        def _record_run_end_once(reason: str) -> None:
            nonlocal run_end_recorded
            if not run_end_recorded:
                run_end_recorded = True
                self._record_run_end(reason)

        try:
            state_key = self._chat_state_key(chat_id)
            image = await asyncio.to_thread(encode_image, fileobj)
            prompt = self.config['vision_prompt'] if prompt is None else prompt

            content = [{'type':'text', 'text':prompt}, {'type':'image_url', \
                        'image_url': {'url':image, 'detail':self.config['vision_detail'] } }]

            extra_tokens = 0
            plugins_used = ()
            try:
                response = await self._common_get_chat_response_vision(
                    chat_id,
                    content,
                    stream=True,
                    user_id=user_id,
                    image_file_id=image_file_id,
                    session_id=session_id,
                )
            finally:
                extra_tokens = self._chat_request_extra_tokens.pop(state_key, 0)
                tool_routing = self._tool_routing_store().pop(state_key, None)

            if self.config['enable_functions']:
                allowed_plugins = (
                    list(tool_routing.active_plugins)
                    if tool_routing is not None
                    else await self.resolve_allowed_plugins(chat_id, session_id, user_id or chat_id)
                )
                request_context = RequestContext(
                    chat_id=chat_id,
                    user_id=user_id or chat_id,
                    session_id=session_id,
                )
                response, plugins_used = await self._handle_function_call(
                    chat_id,
                    response,
                    stream=True,
                    allowed_plugins=allowed_plugins,
                    user_id=user_id or chat_id,
                    request_context=request_context,
                    model_to_use=self.config['vision_model'],
                    retry_plain_text_tool_intent=True,
                    tool_routing=tool_routing,
                )
                if is_direct_result(response):
                    await self.persist_conversation_for_direct_result(chat_id, session_id=session_id)
                    direct_tokens = str(
                        self._estimate_stream_tokens(chat_id, model_to_use=self.config['vision_model']) + extra_tokens
                    )
                    _record_run_end_once("direct_result")
                    yield response, direct_tokens
                    return

            answer = ''
            stream_usage_split = None
            think_filter = StreamingThinkTagFilter()
            images = ResponseImages()
            try:
                async for chunk in response:
                    if is_direct_result(chunk):
                        await self.persist_conversation_for_direct_result(chat_id, session_id=session_id)
                        direct_tokens = str(
                            self._estimate_stream_tokens(chat_id, model_to_use=self.config['vision_model']) + extra_tokens
                        )
                        _record_run_end_once("direct_result")
                        yield chunk, direct_tokens
                        return
                    chunk_split = _response_prompt_completion_tokens(chunk)
                    if chunk_split is not None:
                        stream_usage_split = chunk_split
                    if not stream_chunk_has_choice(chunk):
                        continue
                    content_delta = stream_chunk_text_delta(chunk)
                    if content_delta:
                        visible_delta = images.feed(think_filter.feed(content_delta))
                        if visible_delta or images.preview_suffix:
                            answer += visible_delta
                            yield answer + images.preview_suffix, 'not_finished'
            except Exception as e:
                logger.error("Error processing vision response stream error=%s", type(e).__name__)
                answer += images.feed(think_filter.flush()) + images.finish()
                partial_tokens = (
                    str(self._estimate_stream_tokens(chat_id, answer, self.config['vision_model']) + extra_tokens)
                    if answer
                    else None
                )
                _record_run_end_once("error")
                notice = localized_text('stream_interrupted', self.config.get('bot_language', 'en'))
                yield (answer + "\n\n" + notice if answer else notice), str(partial_tokens or 0)
                return
            finally:
                close_stream = getattr(response, "aclose", None)
                if callable(close_stream):
                    await close_stream()
            answer += images.feed(think_filter.flush()) + images.finish()
            plugins_used = getattr(response, "tools_used", plugins_used)
            history, document, attachments = answer, answer, {}
            if images.images:
                history, document, attachments = await prepare_image_answer(
                    self, chat_id, session_id, answer, images.images, user_id=user_id,
                )
            history = history.strip()
            if not history:
                raise ValueError(EMPTY_MODEL_RESPONSE_ERROR)
            await self._add_to_history(chat_id, role="assistant", content=history, session_id=session_id)
            if stream_usage_split is not None and not plugins_used:
                self._get_chat_states().get_or_create(state_key).usage_split = (
                    stream_usage_split["prompt"],
                    stream_usage_split["completion"],
                )
                tokens_used = str(
                    extra_tokens + stream_usage_split["prompt"] + stream_usage_split["completion"]
                )
            else:
                tokens_used = str(
                    self._estimate_stream_tokens(chat_id, model_to_use=self.config['vision_model']) + extra_tokens
                )

            footer = format_usage_and_plugins_footer(
                show_usage=bool(self.config['show_usage']),
                show_plugins_used=False,
                bot_language=self.config['bot_language'],
                total_tokens=tokens_used,
            )

            answer = history + footer
            if attachments:
                answer = await render_image_answer(self.config, document + footer, attachments, history)
            _record_run_end_once("completed")
            yield answer, tokens_used
        except Exception:
            _record_run_end_once("error")
            raise

    def _count_image_tokens(self, image_bytes: bytes) -> int:
        """Counts the number of tokens for interpreting an image."""
        return count_vision_tokens(
            image_bytes,
            detail=self.config.get('vision_detail', 'auto'),
            log=logger,
        )
