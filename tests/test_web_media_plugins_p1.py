from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import bot.plugins.auto_tts as auto_tts
import bot.plugins.show_me_diagrams as show_me_diagrams
import bot.plugins.webshot as webshot
from bot.media_service import MediaService
from bot.openai_helper import OpenAIHelper
from bot.plugins.auto_tts import AutoTextToSpeech
from bot.plugins.ddg_image_search import DDGImageSearchPlugin
from bot.plugins.ddg_web_search import DDGWebSearchPlugin, _language_from_region
from bot.plugins.show_me_diagrams import ShowMeDiagramsPlugin, _strip_markdown_fences
from bot.plugins.stable_diffusion import StableDiffusionPlugin, _detect_image_mime_type
from bot.plugins.web_research import WebResearchPlugin
from bot.plugins.webshot import WebshotPlugin, _normalize_and_validate_url
from bot.plugins.website_content import WebsiteContentPlugin


# --- 1. ddg_web_search ---


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        ("en", "en"),
        ("en-US", "en"),
        ("en_GB", "en"),
        ("us-en", "en"),
        ("ru", "ru"),
        ("ru-RU", "ru"),
        ("ru_RU", "ru"),
        ("en-ru", "en"),
        ("ru-en", "ru"),
        ("wt-wt", "ru"),
        ("", "ru"),
        (None, "ru"),
    ],
)
def test_language_from_region(region, expected):
    assert _language_from_region(region) == expected


@pytest.mark.asyncio
async def test_ddg_web_search_empty_results_and_none_query():
    gateway = SimpleNamespace(web_search=AsyncMock(return_value={"data": []}))
    helper = SimpleNamespace(gateway_client=gateway)
    plugin = DDGWebSearchPlugin()

    empty_res = await plugin.execute("web_search", helper, query=None)
    assert "error" in empty_res
    gateway.web_search.assert_not_awaited()

    no_results = await plugin.execute("web_search", helper, query="  python  ", region="en-US")
    assert no_results == {"result": "No web search results found."}
    gateway.web_search.assert_awaited_once_with("python", max_results=5, language="en")


# --- 2. ddg_image_search ---


@pytest.mark.asyncio
async def test_ddg_image_search_empty_query_and_exception(caplog):
    gateway = SimpleNamespace(web_search=AsyncMock(side_effect=RuntimeError("boom")))
    helper = SimpleNamespace(gateway_client=gateway)
    plugin = DDGImageSearchPlugin()

    res_empty = await plugin.execute("search_images", helper, query="   ")
    assert res_empty == {"error": "No query provided"}

    with caplog.at_level(logging.ERROR):
        res_err = await plugin.execute("search_images", helper, query="cats")
    assert res_err == {"error": "Image search failed: boom"}


@pytest.mark.asyncio
async def test_ddg_image_search_gif_prefers_gif_and_falls_back_to_photo():
    plugin = DDGImageSearchPlugin()

    gateway_with_gif = SimpleNamespace(
        web_search=AsyncMock(
            return_value={
                "data": [
                    {
                        "images": [
                            {"url": "https://cdn.example/pic.jpg"},
                            {"url": "https://cdn.example/anim.GIF?size=small"},
                        ]
                    }
                ]
            }
        )
    )
    res_gif = await plugin.execute(
        "search_images", SimpleNamespace(gateway_client=gateway_with_gif), query="dance", type="gif"
    )
    assert res_gif == {
        "direct_result": {
            "kind": "gif",
            "format": "url",
            "value": "https://cdn.example/anim.GIF?size=small",
        }
    }

    gateway_no_gif = SimpleNamespace(
        web_search=AsyncMock(
            return_value={
                "data": [
                    {"images": [{"url": "https://cdn.example/only.png"}]}
                ]
            }
        )
    )
    res_fallback = await plugin.execute(
        "search_images", SimpleNamespace(gateway_client=gateway_no_gif), query="dance", type="gif"
    )
    assert res_fallback == {
        "direct_result": {
            "kind": "photo",
            "format": "url",
            "value": "https://cdn.example/only.png",
        }
    }


# --- 3. web_research ---


@pytest.mark.asyncio
async def test_web_research_uses_bot_language_and_handles_none_query():
    gateway = SimpleNamespace(
        web_research=AsyncMock(return_value={"output": "ok"}),
        web_deep_research=AsyncMock(return_value={"output": "deep"}),
    )

    async def fake_chat_completion(**_kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"research_type":"research","reason":"ok"}'))]
        )

    helper = SimpleNamespace(
        config={"light_model": "light"},
        gateway_client=gateway,
        chat_completion=fake_chat_completion,
    )
    plugin = WebResearchPlugin()
    plugin.config = {"bot_language": "en"}

    assert "error" in await plugin.execute("research_articles", helper, query=None)

    res = await plugin.execute("research_articles", helper, query="  rust async  ")
    assert res["result"]["output"] == "ok"
    gateway.web_research.assert_awaited_once_with(
        "rust async", max_results_per_lang=10, output_language="en"
    )


# --- 4. website_content ---


@pytest.mark.asyncio
async def test_website_content_empty_url_and_exception(caplog):
    gateway = SimpleNamespace(web_read=AsyncMock(side_effect=RuntimeError("timeout")))
    helper = SimpleNamespace(gateway_client=gateway)
    plugin = WebsiteContentPlugin()

    assert await plugin.execute("website_content", helper, url="   ") == {"error": "URL not provided"}

    with caplog.at_level(logging.ERROR):
        err = await plugin.execute("website_content", helper, url="https://example.com")
    assert err == {"error": "An unexpected error occurred: timeout"}


# --- 5. stable_diffusion + media_service + openai_helper ---


def test_stable_diffusion_untrusted_flag_and_magic_mime_detection():
    assert StableDiffusionPlugin.returns_untrusted_content is True
    assert _detect_image_mime_type(b"\x89PNG\r\n\x1a\nrest") == "image/png"
    assert _detect_image_mime_type(b"\xff\xd8\xffrest") == "image/jpeg"
    assert _detect_image_mime_type(b"GIF89arest") == "image/gif"
    assert _detect_image_mime_type(b"RIFF\x00\x00\x00\x00WEBPrest") == "image/webp"
    assert _detect_image_mime_type(b"unknown") == "image/png"


@pytest.mark.asyncio
async def test_stable_diffusion_unknown_function_and_raw_file_mime_forwarding():
    plugin = StableDiffusionPlugin()
    helper = SimpleNamespace(
        db=None,
        config={},
        download_file_as_bytes=AsyncMock(return_value=b"\xff\xd8\xffraw-jpeg"),
        edit_image_bytes=AsyncMock(return_value=("https://cdn.example/out.png", "url")),
    )

    unknown = await plugin.execute("nonexistent_fn", helper, prompt="hi")
    assert "error" in unknown

    res = await plugin.execute("edit_image", helper, prompt="brighten", file_id="tg_raw_id")
    assert res["direct_result"]["value"] == "https://cdn.example/out.png"
    helper.edit_image_bytes.assert_awaited_once_with(
        "brighten", b"\xff\xd8\xffraw-jpeg", mime_type="image/jpeg"
    )


@pytest.mark.asyncio
async def test_media_service_and_openai_helper_edit_image_bytes_mime_forwarding():
    gateway = SimpleNamespace(
        image_edit_file=AsyncMock(return_value={"data": [{"url": "https://cdn.example/e.png"}]})
    )
    service = MediaService(
        get_provider=lambda: None,
        get_gateway_client=lambda: gateway,
        get_config=lambda: {"image_model": "img-model", "bot_language": "en"},
        get_bot=lambda: None,
    )

    # Default PNG keeps legacy signature without content_type/filename
    await service.edit_image_bytes("p", b"png-bytes")
    gateway.image_edit_file.assert_awaited_once_with("p", b"png-bytes", model="img-model")

    # Non-PNG passes content_type and filename
    gateway.image_edit_file.reset_mock()
    helper = object.__new__(OpenAIHelper)
    helper._get_media_service = lambda: service
    await helper.edit_image_bytes("p2", b"jpg-bytes", mime_type="image/jpeg")
    gateway.image_edit_file.assert_awaited_once_with(
        "p2",
        b"jpg-bytes",
        model="img-model",
        content_type="image/jpeg",
        filename="source.jpg",
    )


# --- 6. auto_tts ---


@pytest.mark.asyncio
async def test_auto_tts_validation_format_and_error(monkeypatch):
    plugin = AutoTextToSpeech()
    helper = SimpleNamespace(
        config={"tts_response_format": ".mp3"},
        generate_speech=AsyncMock(return_value=(io.BytesIO(b"audio-data"), 5)),
    )

    assert await plugin.execute("text_to_speech", helper, text="   ") == {"error": "Text is required"}

    res = await plugin.execute("text_to_speech", helper, text="hello", user_id=1)
    path = res["direct_result"]["value"]
    try:
        assert path.endswith(".mp3")
        with open(path, "rb") as f:
            assert f.read() == b"audio-data"
    finally:
        if os.path.exists(path):
            os.remove(path)

    helper.generate_speech = AsyncMock(side_effect=RuntimeError("tts down"))
    err = await plugin.execute("text_to_speech", helper, text="hello")
    assert err == {"error": plugin.t("tts_fail")}
    assert "tts down" not in err["error"]


def test_auto_tts_write_temp_audio_cleans_up_on_write_error(monkeypatch, tmp_path):
    created = []

    class BrokenTempFile:
        def __init__(self, path):
            self.name = str(path)
            path.write_bytes(b"")
            created.append(path)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def write(self, _data):
            raise OSError("disk full")

    target = tmp_path / "broken.wav"
    monkeypatch.setattr(auto_tts.tempfile, "NamedTemporaryFile", lambda **_kw: BrokenTempFile(target))

    with pytest.raises(OSError, match="disk full"):
        auto_tts._write_temp_audio(b"abc", ".wav")
    assert not target.exists()


# --- 7. webshot ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("example.com", "https://example.com"),
        ("http://example.com/a", "http://example.com/a"),
        ("example.com:8080/p", "https://example.com:8080/p"),
    ],
)
def test_webshot_normalize_url_valid(raw, expected):
    assert _normalize_and_validate_url(raw) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://example.com/bad url",
        "https://example.com/\nheader",
        "http://",
    ],
)
@pytest.mark.asyncio
async def test_webshot_rejects_invalid_urls(bad_url):
    res = await WebshotPlugin().execute("screenshot_website", helper=None, url=bad_url)
    assert "error" in res


@pytest.mark.asyncio
async def test_webshot_handles_non_200_status(monkeypatch):
    class FakeResp:
        status_code = 502
        headers = {"content-type": "image/png"}

        async def aiter_bytes(self):
            yield b""

    class FakeClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        @asynccontextmanager
        async def stream(self, *_args, **_kw):
            yield FakeResp()

    monkeypatch.setattr(webshot.httpx, "AsyncClient", FakeClient)
    res = await WebshotPlugin().execute("screenshot_website", helper=None, url="example.com")
    assert res == {"error": "Unable to screenshot website"}


# --- 8. show_me_diagrams ---


def test_strip_markdown_fences():
    assert _strip_markdown_fences("```plantuml\n@startuml\nA -> B\n@enduml\n```") == "@startuml\nA -> B\n@enduml"
    assert _strip_markdown_fences("@startuml\nA -> B\n@enduml") == "@startuml\nA -> B\n@enduml"


@pytest.mark.asyncio
async def test_show_me_diagrams_strict_validation_never_calls_ask():
    helper = SimpleNamespace(ask=AsyncMock())
    plugin = ShowMeDiagramsPlugin()

    res_no_type = await plugin.execute("generate_diagram", helper, description="desc")
    assert "error" in res_no_type
    res_bad_type = await plugin.execute("generate_diagram", helper, type="unknown", description="desc")
    assert "error" in res_bad_type
    res_no_desc = await plugin.execute("generate_diagram", helper, type="flowchart", description="   ")
    assert "error" in res_no_desc
    helper.ask.assert_not_awaited()


@pytest.mark.asyncio
async def test_show_me_diagrams_repair_updates_puml_content_and_cleans_up_on_failure(monkeypatch):
    plugin = ShowMeDiagramsPlugin()
    seen_puml_files = []
    seen_png_files = []
    call_count = 0

    def fake_run_repair(args, **_kwargs):
        nonlocal call_count
        call_count += 1
        puml_file = next(a for a in args if str(a).endswith(".puml"))
        png_file = puml_file.rsplit(".", 1)[0] + ".png"
        seen_puml_files.append(puml_file)
        seen_png_files.append(png_file)
        assert "-DPLANTUML_SECURITY_PROFILE=SANDBOX" in args
        if call_count == 1:
            return SimpleNamespace(returncode=1, stdout="", stderr="Syntax error at line 2")
        with open(png_file, "wb") as f:
            f.write(b"png-ok")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(show_me_diagrams.subprocess, "run", fake_run_repair)
    helper = SimpleNamespace(
        ask=AsyncMock(return_value=("```plantuml\n@startuml\nA -> B\n@enduml\n```", 10))
    )

    puml, output_file = await plugin._generate_plantuml("@startuml\nbroken\n@enduml", helper, user_id=1)
    try:
        assert puml == "@startuml\nA -> B\n@enduml"
        assert os.path.exists(output_file)
        assert not os.path.exists(seen_puml_files[0])
    finally:
        if os.path.exists(output_file):
            os.remove(output_file)

    # Now test exhausted retries: includes stderr and removes both .puml and partial .png
    created_pngs = []
    created_pumls = []

    def fake_run_always_fail(args, **_kwargs):
        puml_file = next(a for a in args if str(a).endswith(".puml"))
        png_file = puml_file.rsplit(".", 1)[0] + ".png"
        created_pumls.append(puml_file)
        created_pngs.append(png_file)
        with open(png_file, "wb") as f:
            f.write(b"partial-png")
        return SimpleNamespace(returncode=1, stdout="", stderr="Fatal syntax boom")

    monkeypatch.setattr(show_me_diagrams.subprocess, "run", fake_run_always_fail)
    helper_fail = SimpleNamespace(
        ask=AsyncMock(return_value=("@startuml\nstill broken\n@enduml", 5))
    )
    err_res = await plugin.execute(
        "generate_diagram",
        helper_fail,
        type="flowchart",
        description="test",
        user_id=1,
    )
    assert "error" in err_res
    assert "Fatal syntax boom" in err_res["error"]
    assert not os.path.exists(created_pumls[0])
    assert not os.path.exists(created_pngs[0])
