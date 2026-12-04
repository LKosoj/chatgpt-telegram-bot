from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.plugins.ddg_image_search import DDGImageSearchPlugin
from bot.plugins.ddg_web_search import DDGWebSearchPlugin, _language_from_region


def _make_helper(return_value=None, side_effect=None):
    gateway_client = SimpleNamespace(
        web_search=AsyncMock(return_value=return_value, side_effect=side_effect),
    )
    return SimpleNamespace(gateway_client=gateway_client)


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        ("en-us", "en"),
        ("EN_GB", "en"),
        ("en", "en"),
        ("ru-ru", "ru"),
        ("ru", "ru"),
        ("us-en", "en"),
        ("by_ru", "ru"),
        ("de-de", "ru"),
        ("", "ru"),
        (None, "ru"),
    ],
)
def test_language_from_region(region, expected):
    assert _language_from_region(region) == expected


def test_ddg_web_search_metadata_and_spec():
    plugin = DDGWebSearchPlugin()
    assert plugin.returns_untrusted_content is True
    assert plugin.get_source_name() == "LLMGateway Web Search"

    specs = plugin.get_spec()
    assert len(specs) == 1
    spec = specs[0]
    assert spec["name"] == "web_search"
    assert spec["parameters"]["required"] == ["query"]
    assert set(spec["parameters"]["properties"]) >= {"query", "region", "max_results"}


async def test_ddg_web_search_empty_query_returns_error():
    plugin = DDGWebSearchPlugin()
    helper = _make_helper()

    result = await plugin.execute("web_search", helper, query="   ")

    assert "error" in result
    assert result["error"]
    helper.gateway_client.web_search.assert_not_awaited()


async def test_ddg_web_search_formats_results():
    plugin = DDGWebSearchPlugin()
    helper = _make_helper(
        return_value={
            "data": [
                {"title": "First", "snippet": "Desc 1", "url": "https://example.com/1"},
                {"title": "Second", "snippet": "Desc 2", "link": "https://example.com/2"},
            ]
        }
    )

    result = await plugin.execute(
        "web_search",
        helper,
        query="python testing",
        region="en-us",
        max_results=3,
    )

    helper.gateway_client.web_search.assert_awaited_once_with(
        "python testing",
        max_results=3,
        language="en",
    )
    assert result == {
        "result": [
            {"snippet": "Desc 1", "title": "First", "link": "https://example.com/1"},
            {"snippet": "Desc 2", "title": "Second", "link": "https://example.com/2"},
        ]
    }


async def test_ddg_web_search_no_results():
    plugin = DDGWebSearchPlugin()
    helper = _make_helper(return_value={"data": []})

    result = await plugin.execute("web_search", helper, query="obscure query")

    assert result == {"result": "No web search results found."}


async def test_ddg_web_search_gateway_exception():
    plugin = DDGWebSearchPlugin()
    helper = _make_helper(side_effect=RuntimeError("gateway down"))

    result = await plugin.execute("web_search", helper, query="news")

    assert "error" in result
    assert "gateway down" in result["error"]


def test_ddg_image_search_metadata_and_spec():
    plugin = DDGImageSearchPlugin()
    assert plugin.get_source_name() == "LLMGateway Image Search"

    specs = plugin.get_spec()
    assert len(specs) == 1
    spec = specs[0]
    assert spec["name"] == "search_images"
    assert spec["parameters"]["required"] == ["query"]
    assert spec["parameters"]["properties"]["type"]["enum"] == ["photo", "gif"]


async def test_ddg_image_search_empty_query():
    plugin = DDGImageSearchPlugin()
    helper = _make_helper()

    result = await plugin.execute("search_images", helper, query="")

    assert result == {"error": "No query provided"}
    helper.gateway_client.web_search.assert_not_awaited()


async def test_ddg_image_search_returns_photo_direct_result():
    plugin = DDGImageSearchPlugin()
    helper = _make_helper(
        return_value={
            "data": [
                {"images": [{"url": ""}, {"url": "https://img.example.com/cat.jpg"}]},
            ]
        }
    )

    result = await plugin.execute("search_images", helper, query="cat", region="en")

    helper.gateway_client.web_search.assert_awaited_once_with(
        "cat",
        max_results=10,
        language="en",
        include_images=True,
    )
    assert result == {
        "direct_result": {
            "kind": "photo",
            "format": "url",
            "value": "https://img.example.com/cat.jpg",
        }
    }


async def test_ddg_image_search_prefers_gif_when_requested():
    plugin = DDGImageSearchPlugin()
    helper = _make_helper(
        return_value={
            "data": [
                {
                    "images": [
                        {"url": "https://img.example.com/static.jpg"},
                        {"url": "https://img.example.com/funny.GIF?size=large"},
                    ]
                }
            ]
        }
    )

    result = await plugin.execute("search_images", helper, query="cat", type="gif")

    assert result == {
        "direct_result": {
            "kind": "gif",
            "format": "url",
            "value": "https://img.example.com/funny.GIF?size=large",
        }
    }


async def test_ddg_image_search_gif_falls_back_to_first_photo():
    plugin = DDGImageSearchPlugin()
    helper = _make_helper(
        return_value={
            "data": [
                {"images": [{"url": "https://img.example.com/only.png"}]},
            ]
        }
    )

    result = await plugin.execute("search_images", helper, query="cat", type="gif")

    assert result == {
        "direct_result": {
            "kind": "photo",
            "format": "url",
            "value": "https://img.example.com/only.png",
        }
    }


async def test_ddg_image_search_no_results():
    plugin = DDGImageSearchPlugin()
    helper = _make_helper(return_value={"data": [{"images": []}]})

    result = await plugin.execute("search_images", helper, query="nothing")

    assert result == {"result": "No image results found"}


async def test_ddg_image_search_handles_exception():
    plugin = DDGImageSearchPlugin()
    helper = _make_helper(side_effect=ValueError("bad gateway response"))

    result = await plugin.execute("search_images", helper, query="cat")

    assert result == {"error": "Image search failed: bad gateway response"}
