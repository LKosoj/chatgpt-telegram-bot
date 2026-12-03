from unittest.mock import AsyncMock

import pytest

from bot.plugins import vkusvill as vkusvill_module
from bot.plugins.vkusvill import VkusVillPlugin


def test_vkusvill_spec_exposes_domain_tools():
    plugin = VkusVillPlugin()

    specs = plugin.get_spec()
    names = {spec["name"] for spec in specs}

    assert {
        "shops",
        "products_search",
        "product_details",
        "product_analogs",
        "products_discount",
        "cart_link_create",
        "recipes",
    } <= names
    product_search = next(spec for spec in specs if spec["name"] == "products_search")
    assert product_search["parameters"]["required"] == ["q"]


@pytest.mark.asyncio
async def test_vkusvill_execute_maps_product_search_to_mcp_tool():
    plugin = VkusVillPlugin()
    plugin._call_remote_tool = AsyncMock(return_value={"ok": True})

    result = await plugin.execute(
        "products_search",
        helper=None,
        q="молоко",
        user_id=42,
        chat_id=100,
        request_context=object(),
    )

    assert result == {"ok": True}
    plugin._call_remote_tool.assert_awaited_once_with(
        "vkusvill_products_search",
        {
            "q": "молоко",
            "page": 1,
            "sort": "popularity",
            "vvonly": 1,
        },
    )


@pytest.mark.asyncio
async def test_vkusvill_execute_adds_recipe_defaults():
    plugin = VkusVillPlugin()
    plugin._call_remote_tool = AsyncMock(return_value={"ok": True})

    await plugin.execute("recipes", helper=None, q="сырники")

    plugin._call_remote_tool.assert_awaited_once_with(
        "vkusvill_recipes",
        {
            "q": "сырники",
            "sort": "popularity",
            "page": 1,
            "id_feature_filter": 0,
            "id_cooking_time_filter": 0,
            "id_cooking_method_filter": 0,
            "id_complexity_filter": 0,
            "id_category_filter": 0,
            "id_exclude_allergens_filter": [],
        },
    )


def test_vkusvill_extract_result_parses_mcp_text_json():
    plugin = VkusVillPlugin()
    result = plugin._extract_result({
        "content": [
            {
                "type": "text",
                "text": '{"ok": true, "data": {"items": [{"name": "Молоко"}]}}',
            }
        ]
    })

    assert result == {"ok": True, "data": {"items": [{"name": "Молоко"}]}}


@pytest.mark.asyncio
async def test_vkusvill_strips_message_id_from_arguments():
    plugin = VkusVillPlugin()
    plugin._call_remote_tool = AsyncMock(return_value={"ok": True})

    await plugin.execute(
        "products_search",
        helper=None,
        q="кефир",
        user_id=1,
        chat_id=2,
        message_id=999,
    )

    called_args = plugin._call_remote_tool.await_args.args[1]
    assert "message_id" not in called_args


@pytest.mark.asyncio
async def test_vkusvill_parses_sse_event_stream_response(monkeypatch):
    class _FakeSSEResponse:
        headers = {"content-type": "text/event-stream; charset=utf-8"}
        text = (
            "event: message\n"
            'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{\\"ok\\":true,\\"count\\":3}"}]}}\n\n'
        )

        def raise_for_status(self):
            return None

        def json(self):
            raise AssertionError("json() must not be called for SSE response")

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeSSEResponse()

    monkeypatch.setattr(vkusvill_module.httpx, "AsyncClient", _FakeClient)

    result = await VkusVillPlugin().execute("products_search", helper=None, q="хлеб")
    assert result == {"ok": True, "count": 3}


@pytest.mark.asyncio
async def test_vkusvill_rejects_non_dict_json_response(monkeypatch):
    class _FakeListResponse:
        headers = {"content-type": "application/json"}

        def raise_for_status(self):
            return None

        def json(self):
            return ["unexpected", "list"]

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeListResponse()

    monkeypatch.setattr(vkusvill_module.httpx, "AsyncClient", _FakeClient)

    result = await VkusVillPlugin().execute("products_search", helper=None, q="хлеб")
    assert "error" in result


def test_vkusvill_extract_result_handles_is_error():
    plugin = VkusVillPlugin()
    result = plugin._extract_result({
        "isError": True,
        "content": [{"type": "text", "text": "Invalid product id"}],
    })

    assert "error" in result
    assert "Invalid product id" in result["error"]


def test_vkusvill_extract_result_truncates_large_payload():
    plugin = VkusVillPlugin()
    huge_text = "X" * (plugin.MAX_RESPONSE_CHARS + 5000)

    result = plugin._extract_result({
        "content": [{"type": "text", "text": huge_text}],
    })

    assert result["truncated"] is True
    assert len(result["result"]) == plugin.MAX_RESPONSE_CHARS
