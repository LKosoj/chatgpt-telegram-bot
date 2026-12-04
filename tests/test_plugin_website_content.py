from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.plugins.website_content import WebsiteContentPlugin


def _make_helper(return_value=None, side_effect=None):
    gateway_client = SimpleNamespace(
        web_read=AsyncMock(return_value=return_value or {}, side_effect=side_effect),
    )
    return SimpleNamespace(gateway_client=gateway_client)


def test_website_content_metadata_and_spec():
    plugin = WebsiteContentPlugin()
    assert plugin.returns_untrusted_content is True
    assert plugin.get_source_name() == "LLMGateway Web Read"

    specs = plugin.get_spec()
    assert len(specs) == 1
    spec = specs[0]
    assert spec["name"] == "website_content"
    assert spec["parameters"]["required"] == ["url"]
    assert "url" in spec["parameters"]["properties"]


@pytest.mark.parametrize("bad_url", [None, "", "   ", "\t\n"])
async def test_website_content_empty_url_returns_error(bad_url):
    plugin = WebsiteContentPlugin()
    helper = _make_helper()

    result = await plugin.execute("website_content", helper, url=bad_url)

    assert result == {"error": "URL not provided"}
    helper.gateway_client.web_read.assert_not_awaited()


async def test_website_content_returns_cleaned_title_and_summary():
    plugin = WebsiteContentPlugin()
    helper = _make_helper(
        return_value={
            "title": "Example Article",
            "url": "https://example.com/article",
            "content": "Clean body text without HTML tags.",
        }
    )

    result = await plugin.execute(
        "website_content",
        helper,
        url="  https://example.com/article  ",
    )

    helper.gateway_client.web_read.assert_awaited_once_with("https://example.com/article")
    assert result == {
        "title": "Example Article",
        "summary": "Clean body text without HTML tags.",
    }


async def test_website_content_title_and_content_fallbacks():
    plugin = WebsiteContentPlugin()
    helper = _make_helper(return_value={"url": "https://example.com/redirected"})

    result = await plugin.execute("website_content", helper, url="https://example.com/orig")
    assert result == {"title": "https://example.com/redirected", "summary": ""}

    helper_empty = _make_helper(return_value={})
    result_empty = await plugin.execute("website_content", helper_empty, url="https://example.com/orig")
    assert result_empty == {"title": "https://example.com/orig", "summary": ""}


async def test_website_content_youtube_url_handling():
    plugin = WebsiteContentPlugin()
    yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    helper = _make_helper(
        return_value={
            "title": "Sample Video - YouTube",
            "content": "Video description text",
        }
    )

    result = await plugin.execute("website_content", helper, url=yt_url)

    helper.gateway_client.web_read.assert_awaited_once_with(yt_url)
    assert result == {
        "title": "Sample Video - YouTube",
        "summary": "Video description text",
    }


@pytest.mark.parametrize(
    ("blocked_url", "exc"),
    [
        ("http://127.0.0.1:8080/admin", ValueError("Blocked private IP (SSRF protection)")),
        ("http://169.254.169.254/latest/meta-data/", PermissionError("SSRF target denied")),
        ("file:///etc/passwd", ValueError("Unsupported URL scheme")),
    ],
)
async def test_website_content_ssrf_and_blocked_url_errors(blocked_url, exc):
    plugin = WebsiteContentPlugin()
    helper = _make_helper(side_effect=exc)

    result = await plugin.execute("website_content", helper, url=blocked_url)

    helper.gateway_client.web_read.assert_awaited_once_with(blocked_url)
    assert "error" in result
    assert str(exc) in result["error"]
