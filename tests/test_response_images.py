import base64
import io
import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from bs4 import BeautifulSoup
from PIL import Image

from bot.ai_events import AIMessage, AIResponseEnd, AITextDelta
from bot.ai_providers.fake import FakeAIProvider
from bot.agent_delivery import send_agent_response
from bot.response_images import ResponseImages
from bot.session_files import resolve_session_file_path
from tests.test_phase3_streaming_chat_run import _make_helper_with_fake_provider


def _png(size):
    width, height = size
    pixels = random.Random(0).randbytes(width * height * 3)
    output = io.BytesIO()
    Image.frombytes("RGB", size, pixels).save(output, "PNG")
    return output.getvalue()


def _response_helper(provider, tmp_path):
    helper = _make_helper_with_fake_provider(provider, config_overrides={
        "plugin_storage_root": str(tmp_path / "storage"),
        "output_dir": str(tmp_path / "output"),
        "plots_dir": str(tmp_path / "plots"),
        "data_dir": str(tmp_path / "data"),
    })
    helper.db.register_session_file_async = AsyncMock(return_value={"short_id": "F1"})
    return helper


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_image_response_keeps_png_out_of_text_and_embeds_it_in_html(tmp_path, stream):
    provider = FakeAIProvider()
    helper = _response_helper(provider, tmp_path)
    png = _png((1024, 1024) if stream else (4, 4))
    encoded = base64.b64encode(png).decode()
    before = "Before the image."
    after = "After the image."
    response = f"{before}\n\n![Drawing](data:image/png;base64,{encoded})\n\n{after}"
    if stream:
        image_deltas = [encoded[i:i + 8192] for i in range(0, len(encoded), 8192)]
        deltas = [before + "\n\n!", "[Drawing](data:im", "age/png;base", "64,",
                  *image_deltas, ")\n\n" + after]
    else:
        deltas = [response]
    provider.queue_events((
        *(AITextDelta(delta) for delta in deltas),
        AIResponseEnd(message=AIMessage(role="assistant", content=response), finish_reason="stop"),
    ))

    if stream:
        chunks = [chunk async for chunk in helper.get_chat_response_stream(
            chat_id=101, query="Draw this", user_id=102, session_id="session-1",
        )]
        previews = "".join(text for text, _ in chunks[:-1])
        assert "data:image" not in previews
        assert encoded[:100] not in previews
        result, _ = chunks[-1]
    else:
        result, _ = await helper.get_chat_response(
            chat_id=101, query="Draw this", user_id=102, session_id="session-1",
        )

    payload = result["direct_result"]
    assert payload["kind"] == "file"
    saved = helper.db.register_session_file_async.call_args.kwargs
    assert saved["session_id"] == "session-1"
    assert saved["user_id"] == 102
    assert saved["mime_type"] == "image/png"
    helper.db.get_session_file_by_short_id_async = AsyncMock(return_value=saved)
    resolved = await resolve_session_file_path(helper, "F1", session_id="session-1")
    assert Path(resolved).read_bytes() == png

    report = BeautifulSoup(Path(payload["value"]).read_text(), "html.parser")
    body = report.select_one("div.markdown-body")
    img = body.find("img")
    assert img["alt"] == "[Drawing: F1]"
    assert body.find("small").get_text() == "[Drawing: F1]"
    assert base64.b64decode(img["src"].split(",", 1)[1]) == png
    body_html = str(body)
    assert body_html.index(before) < body_html.index("<img") < body_html.index(after)

    context = helper.db.saved_contexts[-1][0][1]
    assert context["messages"][-1]["content"] == f"{before}\n\n[Drawing: F1]\n\n{after}"
    assert "base64" not in json.dumps(context)
    assert payload["text"] == context["messages"][-1]["content"]

    async def send_document(**kwargs):
        assert b"<img " in kwargs["document"].read()
        return SimpleNamespace(message_id=7)

    bot = SimpleNamespace(send_document=AsyncMock(side_effect=send_document))
    await send_agent_response(
        bot, chat_id=101, response=result, db=helper.db, user_id=102,
        session_id="session-1", storage_root=helper.config["plugin_storage_root"],
    )
    helper.db.register_session_file_async.assert_awaited_once()
    assert not Path(payload["value"]).exists()
    assert Path(saved["local_path"]).is_file()


@pytest.mark.asyncio
async def test_existing_base64_answer_is_converted_before_next_request(tmp_path):
    provider = FakeAIProvider()
    helper = _response_helper(provider, tmp_path)
    png = _png((4, 4))
    encoded = base64.b64encode(png).decode()
    helper.db.context = {"messages": [
        {"role": "user", "content": "Draw this"},
        {"role": "assistant", "content": f"![Old picture](data:image/png;base64,{encoded})"},
    ]}
    provider.queue_events((
        AITextDelta("Next answer"),
        AIResponseEnd(message=AIMessage(role="assistant", content="Next answer"), finish_reason="stop"),
    ))

    await helper.get_chat_response(
        chat_id=101, query="What did you draw?", user_id=102, session_id="session-1",
    )

    request_messages = provider.requests[0].messages
    assert any(msg.get("content") == "[Old picture: F1]" for msg in request_messages)
    assert "base64" not in json.dumps(request_messages)
    assert "base64" not in json.dumps(helper.db.saved_contexts[-1][0][1])
    path = helper.db.register_session_file_async.call_args.kwargs["local_path"]
    assert Path(path).read_bytes() == png


def test_response_image_stream_preserves_regular_links_and_discards_incomplete_payload():
    parser = ResponseImages()
    chunks = ["![Remote](http", "s://example.com/image.png)\n!", "[Broken](data:image/png;",
              "base64,aW1hZ2U="]

    rendered = "".join(parser.feed(chunk) for chunk in chunks) + parser.finish()

    assert rendered == "![Remote](https://example.com/image.png)\n"
    assert not parser.images
