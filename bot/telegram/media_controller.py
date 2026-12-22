from __future__ import annotations

import asyncio
import io
import logging
import mimetypes
import os
import shutil
import warnings
from PIL import Image
from contextlib import nullcontext
from telegram import Update, constants
from telegram.error import BadRequest, TimedOut
from telegram.ext import ContextTypes
from typing import Any

from ..conversation_key import get_conversation_key
from ..i18n import localized_text
from ..request_context import RequestContext
from ..session_files import session_file_path
from . import require_message
from ..telegram_stream import stream_to_telegram
from ..utils import (
    edit_message_with_retry,
    get_reply_to_message_id,
    get_stream_cutoff_values,
    get_thread_id,
    is_direct_result,
    is_group_chat,
    log_exception_shape,
    message_text,
    record_image_request_async,
    record_transcription_seconds_async,
    record_tts_request_async,
    record_vision_tokens_async,
    render_markdown_message_entities,
    send_long_response_as_file,
    should_send_text_as_file,
    split_into_chunks,
    wrap_with_indicator,
)

logger = logging.getLogger(__name__)

AudioSegment = None


def _get_audio_segment_cls():
    global AudioSegment
    if AudioSegment is not None:
        return AudioSegment
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="'audioop' is deprecated.*",
            category=DeprecationWarning,
        )
        from pydub import AudioSegment as imported_audio_segment
    AudioSegment = imported_audio_segment
    return AudioSegment


def _warn_vision_document_without_mime_type(update: Update) -> None:
    """message.document присутствует, но mime_type пуст/None — раньше это падало с
    AttributeError на .startswith(None), теперь vision-хендлер тихо пропускает вложение;
    лог делает пропуск наблюдаемым."""
    logger.warning(
        "telegram handler vision: document attachment has no mime_type (update_id=%s)",
        getattr(update, "update_id", None),
    )


class MediaMixin:
    """Входящие и исходящие медиа: картинки, речь, видео, документы."""

    # Предоставляют ChatGPTTelegramBot и другие его части:
    check_allowed_and_within_budget: Any
    config: dict[str, Any]
    process_message: Any
    _build_busy_status: Any
    _db_call: Any
    _dispatch_session_reset: Any
    _dispatch_user_message: Any
    _download_to_session_cache: Any
    _ensure_active_session_id: Any
    _file_received_text: Any
    _flush_steering_to_buffer: Any
    _forget_inflight_session: Any
    _get_conversation_lock: Any
    _is_forwarded_message: Any
    _message_timestamp: Any
    _normalize_vision_prompt: Any
    _pinned_session_id: Any
    _queue_vision_media_group: Any
    _register_session_file_best_effort: Any
    _remember_inflight_session: Any

    async def image(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Generates an image for the given prompt using DALL·E APIs
        """
        if not self.config['enable_image_generation'] \
                or not await self.check_allowed_and_within_budget(update, context):
            return

        message = require_message(update)
        if message is None:
            return
        assert message.from_user is not None
        image_query = message_text(message)
        if image_query == '':
            await message.reply_text(
                message_thread_id=get_thread_id(update),
                text=localized_text('image_no_prompt', self.config['bot_language'])
            )
            return

        logger.info(f'New image generation request received from user {message.from_user.name} '
                     f'(id: {message.from_user.id})')

        assert update.effective_chat is not None
        chat_id = update.effective_chat.id
        conversation_key = get_conversation_key(update)

        async def _generate():
            session_id = None
            try:
                user_id = message.from_user.id
                session_id = await self._ensure_active_session_id(conversation_key)
                self._remember_inflight_session(conversation_key, session_id)

                image_url, image_size = await self.openai.generate_image(prompt=image_query)
                await record_image_request_async(self.usage, self.config, user_id, image_size)

                short_id: str | None = None
                send_source: Any = image_url
                is_local_file = isinstance(image_url, str) and os.path.isfile(image_url)
                ext = (os.path.splitext(image_url)[1] or ".png") if is_local_file else ".png"
                file_name = f"generated{ext}"
                mime_type = mimetypes.guess_type(file_name)[0] or "image/png"
                entry = await self._register_session_file_best_effort(
                    session_id=session_id,
                    chat_id=chat_id,
                    user_id=user_id,
                    kind="image",
                    origin="generated",
                    file_name=file_name,
                    mime_type=mime_type,
                    summary=image_query[:120],
                )
                if entry and session_id:
                    short_id = entry["short_id"]
                    if is_local_file:
                        try:
                            dest_path = session_file_path(
                                session_id, short_id, file_name, storage_root=self._storage_root()
                            )
                            await asyncio.to_thread(shutil.copy2, image_url, dest_path)
                            if os.path.realpath(image_url) != os.path.realpath(dest_path):
                                try:
                                    os.unlink(image_url)
                                except OSError:
                                    pass
                            size_bytes = dest_path.stat().st_size
                            if callable(getattr(self.db, "update_session_file_fields_async", None)):
                                await self._db_call(
                                    "update_session_file_fields",
                                    session_id,
                                    short_id,
                                    local_path=str(dest_path),
                                    size_bytes=size_bytes,
                                )
                            send_source = str(dest_path)
                        except Exception as cache_exc:
                            logger.warning(
                                "Failed to cache /image output short_id=%s error=%s",
                                short_id,
                                log_exception_shape(cache_exc),
                            )

                caption_kwargs: dict[str, Any] = {"caption": short_id} if short_id else {}
                if self.config['image_receive_mode'] == 'photo':
                    if isinstance(send_source, str) and os.path.isfile(send_source):
                        with open(send_source, "rb") as photo_fh:
                            sent_message = await message.reply_photo(
                                reply_to_message_id=get_reply_to_message_id(self.config, update),
                                photo=photo_fh,
                                **caption_kwargs,
                            )
                    else:
                        sent_message = await message.reply_photo(
                            reply_to_message_id=get_reply_to_message_id(self.config, update),
                            photo=send_source,
                            **caption_kwargs,
                        )
                elif self.config['image_receive_mode'] == 'document':
                    if isinstance(send_source, str) and os.path.isfile(send_source):
                        with open(send_source, "rb") as doc_fh:
                            sent_message = await message.reply_document(
                                reply_to_message_id=get_reply_to_message_id(self.config, update),
                                document=doc_fh,
                                **caption_kwargs,
                            )
                    else:
                        sent_message = await message.reply_document(
                            reply_to_message_id=get_reply_to_message_id(self.config, update),
                            document=send_source,
                            **caption_kwargs,
                        )
                else:
                    raise Exception(
                        f"env variable IMAGE_RECEIVE_MODE has invalid value {self.config['image_receive_mode']}")

                synthetic_response = (
                    {"direct_result": {"kind": "photo", "session_file_short_id": short_id}}
                    if short_id
                    else None
                )
                await self._sync_direct_result_session_files(
                    update,
                    synthetic_response,
                    sent_message,
                    session_id=session_id,
                )
                if short_id and callable(getattr(self.openai, "record_generated_image_turn", None)):
                    try:
                        await self.openai.record_generated_image_turn(
                            conversation_key,
                            image_query,
                            short_id,
                            session_id=session_id,
                        )
                    except Exception as hist_exc:
                        logger.warning(
                            "Failed to record /image turn in conversation history error=%s",
                            log_exception_shape(hist_exc),
                        )

            except Exception as e:
                logger.error("Image generation failed error=%s", log_exception_shape(e))
                await message.reply_text(
                    message_thread_id=get_thread_id(update),
                    reply_to_message_id=get_reply_to_message_id(self.config, update),
                    text=localized_text('image_fail', self.config['bot_language']) + '. ' + localized_text('try_again', self.config['bot_language']),
                    parse_mode=constants.ParseMode.MARKDOWN
                )
            finally:
                self._forget_inflight_session(conversation_key, session_id)

        conversation_lock = await self._get_conversation_lock(conversation_key)
        try:
            async with conversation_lock:
                await wrap_with_indicator(update, context, _generate, constants.ChatAction.UPLOAD_PHOTO)
        finally:
            await self._flush_steering_to_buffer(chat_id)

    async def tts(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Generates an speech for the given input using TTS APIs
        """
        if not self.config['enable_tts_generation'] \
                or not await self.check_allowed_and_within_budget(update, context):
            return

        message = require_message(update)
        if message is None:
            return
        assert message.from_user is not None
        tts_query = message_text(message)
        if tts_query == '':
            await message.reply_text(
                message_thread_id=get_thread_id(update),
                text=localized_text('tts_no_prompt', self.config['bot_language'])
            )
            return

        logger.info(f'New speech generation request received from user {message.from_user.name} '
                     f'(id: {message.from_user.id})')

        async def _generate():
            try:
                user_id = message.from_user.id
                tts_model = await self.openai.get_user_tts_model_async(user_id)
                speech_file, text_length = await self.openai.generate_speech(text=tts_query, user_id=user_id, model=tts_model)
                await record_tts_request_async(self.usage, self.config, user_id, text_length, tts_model)

                audio_format = self.openai.config.get('tts_response_format', 'wav')
                reply_args = {
                    'reply_to_message_id': get_reply_to_message_id(self.config, update),
                }
                if audio_format == 'opus':
                    await message.reply_voice(
                        **reply_args,
                        voice=speech_file
                    )
                else:
                    await message.reply_audio(
                        **reply_args,
                        audio=speech_file,
                        filename=f"speech.{audio_format}"
                    )
                speech_file.close()

            except Exception as e:
                logger.error("Speech generation failed error=%s", log_exception_shape(e))
                await message.reply_text(
                    message_thread_id=get_thread_id(update),
                    reply_to_message_id=get_reply_to_message_id(self.config, update),
                    text=localized_text('tts_fail', self.config['bot_language']) + '. ' + localized_text('try_again', self.config['bot_language']),
                    parse_mode=constants.ParseMode.MARKDOWN
                )

        await wrap_with_indicator(update, context, _generate, constants.ChatAction.UPLOAD_VOICE)

    async def transcribe(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Transcribe audio messages.
        """
        if not self.config['enable_transcription'] or not await self.check_allowed_and_within_budget(update, context):
            return

        if is_group_chat(update) and self.config['ignore_group_transcriptions']:
            logger.info('Transcription coming from group chat, ignoring...')
            return

        if update.edited_message:
            return
        message = require_message(update)
        if message is None:
            return
        assert update.effective_chat is not None
        assert message.from_user is not None

        chat_id = update.effective_chat.id
        conversation_key = get_conversation_key(update)
        # effective_attachment is typed as a broad union across all Telegram content kinds;
        # the MessageHandler filter (AUDIO/VOICE/Document.AUDIO/VIDEO/VIDEO_NOTE/Document.VIDEO)
        # guarantees only attachment kinds with file_unique_id reach this handler.
        filename = message.effective_attachment.file_unique_id  # type: ignore[union-attr]
        file_unique_id = filename
        filename_mp3 = None
        max_retries = 3
        retry_delay = 2

        async def _execute():
            nonlocal filename, filename_mp3
            filename = f'{file_unique_id}'
            filename_mp3 = f'{filename}.mp3'
            bot_language = self.config['bot_language']
            
            # Создаем временную директорию для файлов
            temp_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp')
            try:
                os.makedirs(temp_dir, exist_ok=True)
            except PermissionError:
                # Используем системную временную директорию
                import tempfile
                temp_dir = tempfile.gettempdir()
            file_path = os.path.join(temp_dir, filename)
            file_path_mp3 = os.path.join(temp_dir, filename_mp3)
            
            for attempt in range(max_retries):
                try:
                    try:
                        media_file = await self.application.bot.get_file(message.effective_attachment.file_id)
                        await media_file.download_to_drive(file_path)
                        break
                    except TimedOut:
                        if attempt < max_retries - 1:
                            logger.warning(f"Attempt {attempt + 1} failed with timeout, retrying in {retry_delay} seconds...")
                            await asyncio.sleep(retry_delay)
                            continue
                        raise
                    except Exception as e:
                        logger.error("Transcribe media download attempt failed error=%s", log_exception_shape(e))
                        raise
                except Exception as e:
                    if attempt == max_retries - 1:
                        logger.error("Transcribe media download failed error=%s", log_exception_shape(e))
                        await message.reply_text(
                            message_thread_id=get_thread_id(update),
                            reply_to_message_id=get_reply_to_message_id(self.config, update),
                            text=(
                                f"{localized_text('media_download_fail', bot_language)[0]}. "
                                f"{localized_text('media_download_fail', bot_language)[1]}"
                            ),
                            parse_mode=constants.ParseMode.MARKDOWN
                        )
                        return

            try:
                def _convert_audio():
                    track = _get_audio_segment_cls().from_file(file_path)
                    track.export(file_path_mp3, format="mp3")
                    return track.duration_seconds
                audio_duration_seconds = await asyncio.to_thread(_convert_audio)
                logger.info(f'New transcribe request received from user {message.from_user.name} '
                            f'(id: {message.from_user.id})')

            except Exception as e:
                logger.error("Transcribe media conversion failed error=%s", log_exception_shape(e))
                await message.reply_text(
                    message_thread_id=get_thread_id(update),
                    reply_to_message_id=get_reply_to_message_id(self.config, update),
                    text=localized_text('media_type_fail', bot_language)
                )
                if os.path.exists(file_path):
                    os.remove(file_path)
                if os.path.exists(file_path_mp3):
                    os.remove(file_path_mp3)
                return

            user_id = message.from_user.id
            await self._ensure_usage_tracker(user_id, message.from_user.name)
            request_context = RequestContext(
                chat_id=chat_id,
                user_id=user_id,
                message_id=message.message_id,
                request_id=f"{chat_id}_{message.message_id}",
                session_id=session_id,
            )

            try:
                transcript = await self.openai.transcribe(file_path_mp3)

                await record_transcription_seconds_async(self.usage, self.config, user_id, audio_duration_seconds)

                # check if transcript starts with any of the prefixes
                response_to_transcription = any(transcript.lower().startswith(prefix.lower()) if prefix else False
                                                for prefix in self.config['voice_reply_prompts'])

                if self.config['voice_reply_transcript'] and not response_to_transcription:

                    # Split into chunks of 4096 characters (Telegram's message limit)
                    transcript_output = f"_{localized_text('transcript', bot_language)}:_\n\"{transcript}\""
                    chunks = split_into_chunks(transcript_output)

                    for index, transcript_chunk in enumerate(chunks):
                        await message.reply_text(
                            message_thread_id=get_thread_id(update),
                            reply_to_message_id=get_reply_to_message_id(self.config, update) if index == 0 else None,
                            text=transcript_chunk,
                            parse_mode=None
                        )
                else:
                    # Get the response of the transcript
                    if len(transcript) > 60000:
                        kwargs = {
                            'big_context': True
                        }
                    else:
                        kwargs = {}
                    await self._dispatch_session_reset(chat_id, user_id, reason="request_start", session_id=session_id)
                    with getattr(self.openai, "suppress_auto_usage_recording", nullcontext)():
                        response, total_tokens = await self.openai.get_chat_response(
                            chat_id=chat_id,
                            query=transcript,
                            session_id=session_id,
                            user_id=user_id,
                            request_context=request_context,
                            **kwargs,
                        )

                    await self._record_chat_usage(chat_id, user_id, total_tokens)

                    if is_direct_result(response):
                        return await self._handle_direct_result(update, response, session_id=session_id)
                    
                    # Split into chunks of 4096 characters (Telegram's message limit)
                    transcript_output = (
                        f"_{localized_text('transcript', bot_language)}:_\n\"{transcript}\"\n\n"
                        f"_{localized_text('answer', bot_language)}:_\n{response}"
                    )
                    logger.info(
                        "Transcript response prepared transcript_chars=%d response_chars=%d total_chars=%d",
                        len(transcript or ""),
                        len(response or ""),
                        len(transcript_output),
                    )
                    chunks = split_into_chunks(transcript_output)
                    # Если ответ больше 3х частей, то формируем файл с ответом и отправлем его
                    if should_send_text_as_file(transcript_output, chunks):
                        # Получаем имя текущей сессии
                        sessions = await self._db_call("list_user_sessions", user_id, is_active=1)
                        active_session = next((s for s in sessions if s['is_active']), None)
                        session_name = active_session['session_name'] if active_session else 'transcription'
                        
                        await send_long_response_as_file(self.config, update, transcript_output, session_name)
                    else:
                        for index, transcript_chunk in enumerate(chunks):
                            await message.reply_text(
                                message_thread_id=get_thread_id(update),
                                reply_to_message_id=get_reply_to_message_id(self.config, update) if index == 0 else None,
                                text=transcript_chunk,
                                parse_mode=None
                            )

            except Exception as e:
                logger.error("Transcribe response handling failed error=%s", log_exception_shape(e))
                await message.reply_text(
                    message_thread_id=get_thread_id(update),
                    reply_to_message_id=get_reply_to_message_id(self.config, update),
                    text=localized_text('transcribe_fail', bot_language) + '. ' + localized_text('try_again', bot_language),
                    parse_mode=constants.ParseMode.MARKDOWN
                )
            finally:
                # Очищаем временные файлы
                if os.path.exists(file_path):
                    os.remove(file_path)
                if os.path.exists(file_path_mp3):
                    os.remove(file_path_mp3)

        conversation_lock = await self._get_conversation_lock(conversation_key)
        try:
            async with conversation_lock:
                session_id = await self._pinned_session_id(conversation_key, None)
                self._remember_inflight_session(conversation_key, session_id)
                try:
                    await wrap_with_indicator(update, context, _execute, constants.ChatAction.TYPING)
                finally:
                    self._forget_inflight_session(conversation_key, session_id)
        finally:
            await self._flush_steering_to_buffer(chat_id)

    async def _process_vision_media_group(self, items: list[dict]) -> None:
        if not items:
            return
        items = sorted(items, key=lambda item: (item["message_timestamp"], item["message_id"]))
        first_item = items[0]
        update = first_item["update"]
        context = first_item["context"]
        chat_id = first_item["chat_id"]
        conversation_key = get_conversation_key(update)
        user_id = first_item["user_id"]
        prompt = self._normalize_vision_prompt(items)

        if is_group_chat(update):
            if self.config.get('ignore_group_vision', False):
                logger.info('Vision media group coming from group chat, ignoring...')
                return
            trigger_keyword = self.config.get('group_trigger_keyword', '')
            captions = [
                (item.get("caption") or "").strip().lower()
                for item in items
                if (item.get("caption") or "").strip()
            ]
            if trigger_keyword and not any(
                caption.startswith(trigger_keyword.lower()) for caption in captions
            ):
                logger.info('Vision media group coming from group chat with wrong keyword, ignoring...')
                return

        session_id = first_item.get("session_id")
        if not session_id:
            session_id = await self._ensure_active_session_id(conversation_key)

        self._remember_inflight_session(conversation_key, session_id)
        try:
            for item in items:
                await self._db_call("save_image", item["user_id"], item["chat_id"], item["file_id"])
                item_file_name = item.get("file_name") or f"photo_{item['message_id']}.jpg"
                item["session_file_name"] = item_file_name
                item["session_file_entry"] = await self._register_session_file_best_effort(
                    session_id=session_id,
                    chat_id=item["chat_id"],
                    user_id=item["user_id"],
                    kind="image",
                    origin="user_upload",
                    telegram_file_id=item["file_id"],
                    telegram_message_id=item["message_id"],
                    file_name=item_file_name,
                    mime_type=item.get("mime_type") or "image/jpeg",
                    size_bytes=item.get("file_size"),
                )

            if not self.config['enable_vision']:
                return

            if not prompt:
                if not any(item.get("session_file_entry") for item in items):
                    await update.effective_message.reply_text(
                        message_thread_id=get_thread_id(update),
                        text=localized_text("error", self.config["bot_language"]),
                    )
                    return
                for item in items:
                    entry = item.get("session_file_entry")
                    if entry and session_id:
                        await self._download_to_session_cache(
                            context,
                            session_id,
                            entry["short_id"],
                            item["file_id"],
                            item.get("session_file_name"),
                        )
                await update.effective_message.reply_text(
                    message_thread_id=get_thread_id(update),
                    text=await self._file_received_text(conversation_key, session_id, [
                        (item.get("session_file_name"), item.get("session_file_entry")) for item in items
                    ])
                )
                return

            request_id = f"{chat_id}_{first_item['message_id']}"
            await self._dispatch_user_message(
                chat_id, user_id,
                request_id=request_id,
                text=prompt,
                has_image=True,
                has_voice=False,
                is_command=False,
                ts=first_item["message_timestamp"],
                session_id=session_id,
            )
            await self._dispatch_session_reset(chat_id, user_id, reason="request_start", session_id=session_id)

            async def _execute():
                bot_language = self.config['bot_language']
                fileobjs = []
                image_file_ids = []
                try:
                    telegram_api = self.application.bot if self.application else context.bot
                    for item in items:
                        media_file = await telegram_api.get_file(item["file_id"])
                        raw_bytes = bytes(await media_file.download_as_bytearray())
                        entry = item.get("session_file_entry")
                        if entry and session_id:
                            await self._cache_session_file_bytes(
                                session_id,
                                entry["short_id"],
                                item.get("session_file_name"),
                                raw_bytes,
                            )
                        temp_file = io.BytesIO(raw_bytes)
                        temp_file_png = io.BytesIO()
                        def _convert_media_group_image(_src=temp_file, _dst=temp_file_png):
                            img = Image.open(_src)
                            img.save(_dst, format='PNG')
                        await asyncio.to_thread(_convert_media_group_image)
                        fileobjs.append(temp_file_png)
                        image_file_ids.append(item["file_id"])
                except Exception as e:
                    logger.error("Vision media group download/convert failed error=%s", log_exception_shape(e))
                    await update.effective_message.reply_text(
                        message_thread_id=get_thread_id(update),
                        reply_to_message_id=get_reply_to_message_id(self.config, update),
                        text=localized_text('vision_fail', bot_language) + '. ' + localized_text('try_again', bot_language)
                    )
                    return

                await self._ensure_usage_tracker(user_id, update.message.from_user.name)

                total_tokens = 0
                try:
                    interpret_images = getattr(self.openai, "interpret_images", None)
                    if callable(interpret_images):
                        with getattr(self.openai, "suppress_auto_usage_recording", nullcontext)():
                            interpretation, total_tokens = await interpret_images(
                                chat_id,
                                fileobjs,
                                prompt=prompt,
                                user_id=user_id,
                                image_file_ids=image_file_ids,
                                session_id=session_id,
                            )
                    else:
                        raise RuntimeError("OpenAI helper does not support multi-image vision requests")

                    if is_direct_result(interpretation):
                        await self._handle_direct_result(update, interpretation, session_id=session_id)
                        await record_vision_tokens_async(self.usage, self.config, user_id, total_tokens)
                        return

                    await self._send_markdown_or_plain(update, interpretation)
                except Exception as e:
                    logger.error("Vision media group interpretation failed error=%s", log_exception_shape(e))
                    await update.effective_message.reply_text(
                        message_thread_id=get_thread_id(update),
                        reply_to_message_id=get_reply_to_message_id(self.config, update),
                        text=localized_text('vision_fail', bot_language) + '. ' + localized_text('try_again', bot_language)
                    )
                await record_vision_tokens_async(self.usage, self.config, user_id, total_tokens)

            busy_status = self._build_busy_status(update, context, chat_id, user_id, session_id)
            # Why: параллельный текстовый prompt по этому же conversation_key пишет в
            # self.openai.conversations под conversation_lock (process_message, :3943-3944);
            # альбом должен брать тот же замок, иначе гонка по истории разговора.
            conversation_lock = await self._get_conversation_lock(conversation_key)
            try:
                async with conversation_lock:
                    try:
                        await busy_status.start()
                        await _execute()
                    finally:
                        await busy_status.stop()
            finally:
                await self._flush_steering_to_buffer(chat_id)
        finally:
            self._forget_inflight_session(conversation_key, session_id)

    async def vision(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Interpret image using vision model.
        """
        if not (self.config['enable_vision'] or self.config['enable_image_generation']) \
                or not await self.check_allowed_and_within_budget(update, context):
            return

        if update.edited_message:
            return
        message = require_message(update)
        if message is None:
            return
        assert update.effective_chat is not None
        assert message.from_user is not None

        chat_id = update.effective_chat.id
        conversation_key = get_conversation_key(update)
        user_id = message.from_user.id
        prompt = message.caption
        logger.info(f"Vision handler called for chat_id: {chat_id}, user_id: {user_id}")

        # Cleanup old images first
        await self._db_call("cleanup_old_images")

        if getattr(message, "media_group_id", None):
            if is_group_chat(update) and self.config.get('ignore_group_vision', False):
                return
            session_id = await self._pinned_session_id(conversation_key, None)
            await self._queue_vision_media_group(update, context, session_id)
            return

        if is_group_chat(update):
            trigger = self.config.get('group_trigger_keyword', '')
            if self.config.get('ignore_group_vision', False) or (
                trigger and not (prompt or '').lower().startswith(trigger.lower())
            ):
                return

        session_id = await self._ensure_active_session_id(conversation_key)
        prompt = self._normalize_vision_prompt([{
            "caption": prompt,
            "is_forwarded": self._is_forwarded_message(message),
        }])

        image: Any = None
        session_file_entry: dict[str, Any] | None = None
        image_file_name: str | None = None
        # Store the image in database
        if len(message.photo) > 0:
            image = message.photo[-1]
            file_id = image.file_id
            logger.info("Storing photo for user_id=%s chat_id=%s", user_id, chat_id)
            await self._db_call("save_image", user_id, chat_id, file_id)
            image_file_name = f"photo_{message.message_id}.jpg"
            session_file_entry = await self._register_session_file_best_effort(
                session_id=session_id,
                chat_id=chat_id,
                user_id=user_id,
                kind="image",
                origin="user_upload",
                telegram_file_id=file_id,
                telegram_message_id=message.message_id,
                file_name=image_file_name,
                mime_type="image/jpeg",
                size_bytes=getattr(image, "file_size", None),
            )
        elif message.document and message.document.mime_type and message.document.mime_type.startswith('image/'):
            image = message.document
            file_id = image.file_id
            logger.info("Storing image document for user_id=%s chat_id=%s", user_id, chat_id)
            await self._db_call("save_image", user_id, chat_id, file_id)
            image_file_name = getattr(image, "file_name", None) or f"image_{message.message_id}.jpg"
            session_file_entry = await self._register_session_file_best_effort(
                session_id=session_id,
                chat_id=chat_id,
                user_id=user_id,
                kind="image",
                origin="user_upload",
                telegram_file_id=file_id,
                telegram_message_id=message.message_id,
                file_name=image_file_name,
                mime_type=image.mime_type,
                size_bytes=getattr(image, "file_size", None),
            )
        elif message.document and not message.document.mime_type:
            _warn_vision_document_without_mime_type(update)

        if not self.config['enable_vision']:
            return

        # Only proceed with vision if there's a caption or it's a valid vision request
        if prompt or (is_group_chat(update) and not self.config['ignore_group_vision']):
            if image is None:
                logger.warning("Vision handler received no supported image attachment")
                return

            message_id = message.message_id
            request_id = f"{chat_id}_{message_id}"
            request_started_at = self._message_timestamp(update)
            await self._dispatch_user_message(
                chat_id, user_id,
                request_id=request_id,
                text=prompt or "",
                has_image=True,
                has_voice=False,
                is_command=False,
                ts=request_started_at,
                session_id=session_id,
            )
            await self._dispatch_session_reset(chat_id, user_id, reason="request_start", session_id=session_id)

            async def _execute():
                bot_language = self.config['bot_language']
                try:
                    telegram_api = self.application.bot if getattr(self, "application", None) else context.bot
                    media_file = await telegram_api.get_file(image.file_id)
                    raw_bytes = bytes(await media_file.download_as_bytearray())
                    if session_file_entry and session_id:
                        await self._cache_session_file_bytes(
                            session_id,
                            session_file_entry["short_id"],
                            image_file_name,
                            raw_bytes,
                        )
                    temp_file = io.BytesIO(raw_bytes)
                except Exception as e:
                    logger.error("Vision media download failed error=%s", log_exception_shape(e))
                    await message.reply_text(
                        message_thread_id=get_thread_id(update),
                        reply_to_message_id=get_reply_to_message_id(self.config, update),
                        text=(
                            f"{localized_text('media_download_fail', bot_language)[0]}. "
                            f"{localized_text('media_download_fail', bot_language)[1]}"
                        ),
                        parse_mode=constants.ParseMode.MARKDOWN
                    )
                    return

                # convert jpg from telegram to png as understood by openai

                temp_file_png = io.BytesIO()

                try:
                    def _convert_image():
                        img = Image.open(temp_file)
                        img.save(temp_file_png, format='PNG')
                    await asyncio.to_thread(_convert_image)
                    logger.info(f'New vision request received from user {message.from_user.name} '
                                f'(id: {message.from_user.id})')

                except Exception as e:
                    logger.error("Vision media conversion failed error=%s", log_exception_shape(e))
                    await message.reply_text(
                        message_thread_id=get_thread_id(update),
                        reply_to_message_id=get_reply_to_message_id(self.config, update),
                        text=localized_text('media_type_fail', bot_language)
                    )
                    return

                user_id = message.from_user.id
                await self._ensure_usage_tracker(user_id, message.from_user.name)
                total_tokens = 0

                async def _run_vision_model_request():
                    nonlocal total_tokens
                    if self.config['stream']:

                        stream_response = self.openai.interpret_image_stream(
                            chat_id=chat_id,
                            fileobj=temp_file_png,
                            prompt=prompt,
                            user_id=user_id,
                            image_file_id=file_id,
                            session_id=session_id,
                        )

                        # T12: vision-стрим — обычный "легаси" цикл без
                        # rich-режима (в этой функции rich_stream_active
                        # никогда не вычисляется), поэтому весь цикл целиком
                        # отдаём общему рендереру. См.
                        # docs/remediation_2026-09-04/T12-telegram-stream.md.
                        sent_any = False

                        async def _edit(message_id, text, markdown):
                            await edit_message_with_retry(
                                context, chat_id, str(message_id), text=text, markdown=markdown,
                            )

                        async def _send(text, markdown):
                            nonlocal sent_any
                            reply_to = None if sent_any else get_reply_to_message_id(self.config, update)
                            sent_any = True
                            return await message.reply_text(
                                message_thread_id=get_thread_id(update),
                                reply_to_message_id=reply_to,
                                text=text,
                            )

                        async def _on_direct_result(content, tokens):
                            await self._handle_direct_result(update, content, session_id=session_id)
                            await record_vision_tokens_async(self.usage, self.config, user_id, tokens)

                        with getattr(self.openai, "suppress_auto_usage_recording", nullcontext)():
                            outcome = await stream_to_telegram(
                                stream_response,
                                edit=_edit,
                                send=_send,
                                cutoff_for=lambda content: get_stream_cutoff_values(update, content),
                                on_direct_result=_on_direct_result,
                            )
                        if outcome.direct_result is not None:
                            return
                        total_tokens = outcome.total_tokens
                        if outcome.final_text and not outcome.delivered:
                            logger.warning("Vision stream response could not be delivered")
                            await record_vision_tokens_async(self.usage, self.config, user_id, total_tokens)
                            await message.reply_text(
                                message_thread_id=get_thread_id(update),
                                reply_to_message_id=get_reply_to_message_id(self.config, update),
                                text=localized_text('stream_delivery_failed', bot_language),
                            )
                            return

                    else:

                        try:
                            with getattr(self.openai, "suppress_auto_usage_recording", nullcontext)():
                                interpretation, total_tokens = await self.openai.interpret_image(
                                    chat_id,
                                    temp_file_png,
                                    prompt=prompt,
                                    user_id=user_id,
                                    image_file_id=file_id,
                                    session_id=session_id,
                                )

                            if is_direct_result(interpretation):
                                await self._handle_direct_result(update, interpretation, session_id=session_id)
                                await record_vision_tokens_async(self.usage, self.config, user_id, total_tokens)
                                return

                            try:
                                for index, (text, entities) in enumerate(render_markdown_message_entities(interpretation)):
                                    await message.reply_text(
                                        message_thread_id=get_thread_id(update),
                                        reply_to_message_id=get_reply_to_message_id(self.config, update) if index == 0 else None,
                                        text=text,
                                        parse_mode=None,
                                        entities=entities,
                                    )
                            except BadRequest:
                                try:
                                    await message.reply_text(
                                        message_thread_id=get_thread_id(update),
                                        reply_to_message_id=get_reply_to_message_id(self.config, update),
                                        text=interpretation
                                    )
                                except Exception as e:
                                    logger.error(
                                        "Vision stream fallback reply failed error=%s",
                                        type(e).__name__,
                                    )
                                    await message.reply_text(
                                        message_thread_id=get_thread_id(update),
                                        reply_to_message_id=get_reply_to_message_id(self.config, update),
                                        text=localized_text('vision_fail', bot_language) + '. ' + localized_text('try_again', bot_language)
                                    )
                        except Exception as e:
                            logger.error("Vision stream reply failed error=%s", log_exception_shape(e))
                            await message.reply_text(
                                message_thread_id=get_thread_id(update),
                                reply_to_message_id=get_reply_to_message_id(self.config, update),
                                text=localized_text('vision_fail', bot_language) + '. ' + localized_text('try_again', bot_language)
                            )
                    await record_vision_tokens_async(self.usage, self.config, user_id, total_tokens)

                busy_status = self._build_busy_status(update, context, chat_id, user_id, session_id)
                await busy_status.start()
                try:
                    await _run_vision_model_request()
                finally:
                    await busy_status.stop()

            conversation_lock = await self._get_conversation_lock(conversation_key)
            try:
                async with conversation_lock:
                    self._remember_inflight_session(conversation_key, session_id)
                    try:
                        await wrap_with_indicator(update, context, _execute, constants.ChatAction.TYPING)
                    finally:
                        self._forget_inflight_session(conversation_key, session_id)
            finally:
                await self._flush_steering_to_buffer(chat_id)
        else:
            # If no caption, cache image in session files and acknowledge receipt
            if not session_file_entry:
                await message.reply_text(
                    message_thread_id=get_thread_id(update),
                    text=localized_text("error", self.config["bot_language"]),
                )
                return
            if session_file_entry and session_id and image is not None:
                await self._download_to_session_cache(
                    context,
                    session_id,
                    session_file_entry["short_id"],
                    image.file_id,
                    image_file_name,
                )
            await message.reply_text(
                message_thread_id=get_thread_id(update),
                text=await self._file_received_text(conversation_key, session_id, [
                    (image_file_name, session_file_entry)
                ])
            )

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Catch-all handler for non-image/non-audio/non-video document uploads.
        Registers the file in session_files, caches it on disk, and either
        acknowledges receipt or forwards the caption to process_message.
        """
        if update.edited_message:
            return
        if not await self.check_allowed_and_within_budget(update, context):
            return
        message = require_message(update)
        if message is None:
            return
        document = getattr(message, "document", None)
        if document is None:
            return
        assert update.effective_chat is not None
        assert message.from_user is not None

        caption = (message.caption or "").strip()
        if is_group_chat(update):
            trigger_keyword = self.config.get("group_trigger_keyword", "")
            if trigger_keyword and not caption.lower().startswith(trigger_keyword.lower()):
                logger.info("Document coming from group chat with wrong keyword, ignoring...")
                return

        chat_id = update.effective_chat.id
        conversation_key = get_conversation_key(update)
        user_id = message.from_user.id
        session_id = await self._ensure_active_session_id(conversation_key)
        file_name = getattr(document, "file_name", None) or "document"
        mime_type = getattr(document, "mime_type", None)
        file_size = getattr(document, "file_size", None)

        self._remember_inflight_session(conversation_key, session_id)
        try:
            entry = await self._register_session_file_best_effort(
                session_id=session_id,
                chat_id=chat_id,
                user_id=user_id,
                kind="document",
                origin="user_upload",
                telegram_file_id=document.file_id,
                telegram_message_id=message.message_id,
                file_name=file_name,
                mime_type=mime_type,
                size_bytes=file_size,
            )

            if entry and session_id:
                short_id = entry["short_id"]
                await self._download_to_session_cache(
                    context,
                    session_id,
                    short_id,
                    document.file_id,
                    file_name,
                )
            else:
                short_id = None

            if not caption:
                if short_id is None:
                    logger.warning(
                        "Document registration failed for chat_id=%s file_name=%s; skipping acknowledgment",
                        chat_id,
                        file_name,
                    )
                    await message.reply_text(
                        message_thread_id=get_thread_id(update),
                        text=localized_text("error", self.config["bot_language"]),
                    )
                    return
                text = await self._file_received_text(
                    conversation_key, session_id, [(file_name, entry)]
                )
                await message.reply_text(
                    message_thread_id=get_thread_id(update),
                    text=text,
                )
                return

            await self.process_message(caption, update, context, session_id=session_id)

        finally:
            self._forget_inflight_session(conversation_key, session_id)
