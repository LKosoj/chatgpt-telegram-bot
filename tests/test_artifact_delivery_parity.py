"""Обычный ответ (handle_direct_result) и фоновая доставка (send_agent_response)
отправляют файлы по одним правилам: каждый тест гоняет оба пути."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from bot.messengers import BadRequest, TimedOut

from bot.agent_delivery import send_agent_response
from bot.utils import ArtifactDeliveryError, handle_direct_result


@pytest.fixture(params=["reply", "background"])
def route(request):
    """photo/document/text — функции отправки пути, deliver — сама доставка."""
    photo, animation, document, text = (AsyncMock(return_value=SimpleNamespace(message_id=i)) for i in range(1, 5))
    if request.param == "reply":
        message = SimpleNamespace(
            message_id=100, is_topic_message=False, message_thread_id=None, reply_to_message=None,
            reply_photo=photo, reply_animation=animation, reply_document=document, reply_text=text,
        )
        update = SimpleNamespace(
            message=message, effective_message=message, callback_query=None,
            effective_chat=SimpleNamespace(id=123, type="private"),
        )
        config = {"enable_quoting": False, "bot_language": "en"}

        async def deliver(payload):
            return await handle_direct_result(config, update, {"direct_result": payload})
    else:
        bot = SimpleNamespace(
            send_photo=photo, send_animation=animation, send_document=document, send_message=text,
        )

        async def deliver(payload):
            return await send_agent_response(bot, chat_id=123, response={"direct_result": payload})
    return SimpleNamespace(photo=photo, document=document, text=text, deliver=deliver)


def _final(*artifacts):
    return {"kind": "final", "format": "mixed", "text": "Готово", "artifacts": list(artifacts)}


def _photo_url(**extra):
    return {"kind": "photo", "format": "url", "value": "https://example.com/a.png", **extra}


async def test_unreachable_optional_photo_is_skipped(route):
    route.photo.side_effect = BadRequest("Failed to get http url content")

    await route.deliver(_final(_photo_url(optional=True)))

    route.text.assert_awaited_once()


@pytest.mark.parametrize("optional, error", [
    (False, "Failed to get http url content"),
    (True, "Chat not found"),
])
async def test_other_photo_failures_are_not_hidden(route, optional, error):
    route.photo.side_effect = BadRequest(error)

    with pytest.raises((BadRequest, ArtifactDeliveryError), match=error):
        await route.deliver(_final(_photo_url(optional=optional)))


async def test_caption_drops_citation_markers(route):
    await route.deliver(_photo_url(caption="Схема \ue200cite\ue202turn0search0\ue201"))

    assert route.photo.await_args.kwargs["caption"] == "Схема"


async def test_oversized_photo_goes_as_document(route, tmp_path):
    path = tmp_path / "wide.png"
    Image.new("1", (10001, 1)).save(path)

    await route.deliver({"kind": "photo", "format": "path", "value": str(path)})

    route.document.assert_awaited_once()
    route.photo.assert_not_awaited()


async def test_rejected_photo_is_resent_as_bytes(route, tmp_path):
    path = tmp_path / "small.png"
    Image.new("1", (10, 10)).save(path)
    route.photo.side_effect = [BadRequest("Photo_invalid_dimensions"), SimpleNamespace(message_id=1)]

    await route.deliver({"kind": "photo", "format": "path", "value": str(path)})

    assert route.photo.await_count == 2


async def test_photo_timeout_is_not_retried(route, tmp_path):
    path = tmp_path / "small.png"
    Image.new("1", (10, 10)).save(path)
    route.photo.side_effect = TimedOut()

    with pytest.raises(TimedOut):
        await route.deliver({"kind": "photo", "format": "path", "value": str(path)})

    route.photo.assert_awaited_once()
