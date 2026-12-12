import asyncio
import contextlib
import logging
import os
import tempfile
from typing import Dict, List

from .plugin import Plugin

logger = logging.getLogger(__name__)


def _write_temp_audio(data: bytes, suffix: str) -> str:
    temp_file_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file_path = temp_file.name
            temp_file.write(data)
        return temp_file_path
    except Exception:
        if temp_file_path:
            with contextlib.suppress(OSError):
                os.remove(temp_file_path)
        raise


class AutoTextToSpeech(Plugin):
    """
    A plugin to convert text to speech using Openai Speech API
    """

    def get_source_name(self) -> str:
        return "TTS"

    def get_spec(self) -> List[Dict]:
        return [{
            "name": "text_to_speech",
            "description": "Convert text to speech",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to convert to speech"},
                },
                "required": ["text"],
            },
        }]

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        text = (kwargs.get('text') or '').strip()
        if not text:
            return {"error": "Text is required"}

        try:
            recorder = getattr(helper, 'record_media_usage', None)
            speech_args = {'text': text, 'user_id': kwargs.get('user_id')}
            if callable(recorder):
                model = await helper.get_user_tts_model_async(kwargs.get('user_id'))
                speech_args['model'] = model
            audio_buffer, _text_length = await helper.generate_speech(**speech_args)
            if callable(recorder):
                await recorder(kwargs.get('user_id'), _text_length, kind='tts', model=model)
            fmt = (helper.config.get('tts_response_format') or 'wav').lstrip('.') or 'wav'
            suffix = "." + fmt
            temp_file_path = await asyncio.to_thread(
                _write_temp_audio,
                audio_buffer.getvalue(),
                suffix,
            )
        except Exception as e:
            logger.exception("TTS generation failed")
            return {"error": self.t("tts_fail")}
        return {
            'direct_result': {
                'kind': 'file',
                'format': 'path',
                'value': temp_file_path
            }
        }
