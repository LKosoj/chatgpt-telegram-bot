import pytest

from bot.plugin_manager import PluginManager
from bot.plugins import pravo_gov_ru_api as pravo_module
from bot.plugins.pravo_gov_ru_api import PravoGovRuAPIPlugin


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


def _fake_async_client(calls, payloads):
    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            assert kwargs.get("timeout") == 10.0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None):
            params = params or {}
            calls.append((url, dict(params)))
            endpoint = url.rsplit("/api", 1)[-1]
            return FakeResponse(payloads[endpoint])

    return FakeAsyncClient


@pytest.fixture(autouse=True)
def clear_pravo_reference_cache():
    PravoGovRuAPIPlugin._reference_cache.clear()


def test_plugin_manager_exposes_namespaced_pravo_tool():
    manager = PluginManager(config={"plugins": ["pravo_gov_ru_api"]})

    specs = manager.get_functions_specs(
        helper=None,
        model_to_use="llmgateway/high",
        allowed_plugins=["pravo_gov_ru_api"],
    )

    names = [spec["function"]["name"] for spec in specs]
    assert names == ["pravo_gov_ru_api_search_documents"]
    assert manager.to_canonical_function_name("pravo_gov_ru_api_search_documents") == "pravo_gov_ru_api.search_documents"


@pytest.mark.asyncio
async def test_search_resolves_references_and_formats_results(monkeypatch):
    calls = []
    payloads = {
        "/PublicBlocks": [
            {"code": "government", "name": "Органы государственной власти"}
        ],
        "/DocumentTypes": [{"id": "doc-type-id", "name": "Федеральный закон"}],
        "/SignatoryAuthorities": [
            {"id": "authority-id", "name": "Государственная Дума"}
        ],
        "/Categories": [{"id": "category-id", "name": "Конституционный строй"}],
        "/Documents": {
            "items": [
                {
                    "complexName": "Федеральный закон о тестировании",
                    "eoNumber": "0001202605010001",
                    "publishDateShort": "01.05.2026",
                }
            ]
        },
    }
    monkeypatch.setattr(
        pravo_module.httpx,
        "AsyncClient",
        _fake_async_client(calls, payloads),
    )

    result = await PravoGovRuAPIPlugin().execute(
        "search_documents",
        helper=None,
        query="тестирование",
        document_type="Федеральный закон",
        signatory_authority="Государственная Дума",
        block="органы государственной власти",
        category="Конституционный",
        page_size=30,
        PublishDateFrom="01.01.2026",
    )

    assert result["source"] == "publication.pravo.gov.ru"
    assert result["result"] == [
        {
            "title": "Федеральный закон о тестировании",
            "eo_number": "0001202605010001",
            "number": None,
            "document_type": None,
            "signatory_authority": None,
            "publish_date": "01.05.2026",
            "link": "https://publication.pravo.gov.ru/document/0001202605010001",
        }
    ]

    documents_params = [
        params for url, params in calls if url.endswith("/Documents")
    ][0]
    assert documents_params["Name"] == "тестирование"
    assert documents_params["Block"] == "government"
    assert documents_params["DocumentTypeId"] == "doc-type-id"
    assert documents_params["SignatoryAuthorityId"] == "authority-id"
    assert documents_params["CategoryId"] == "category-id"
    assert documents_params["PublishDateFrom"] == "01.01.2026"
    assert documents_params["PageSize"] == 30


@pytest.mark.asyncio
async def test_get_document_by_eo_number(monkeypatch):
    calls = []
    payloads = {
        "/Document": {
            "complexName": "Указ Президента Российской Федерации",
            "eoNumber": "0001202605020002",
            "publishDateShort": "02.05.2026",
            "text": "Официальный текст",
        }
    }
    monkeypatch.setattr(
        pravo_module.httpx,
        "AsyncClient",
        _fake_async_client(calls, payloads),
    )

    result = await PravoGovRuAPIPlugin().execute(
        "search_documents",
        helper=None,
        eo_number="0001202605020002",
    )

    assert calls == [
        (
            "https://publication.pravo.gov.ru/api/Document",
            {"eoNumber": "0001202605020002"},
        )
    ]
    assert result["result"]["title"] == "Указ Президента Российской Федерации"
    assert result["result"]["text"] == "Официальный текст"
    assert (
        result["result"]["link"]
        == "https://publication.pravo.gov.ru/document/0001202605020002"
    )


@pytest.mark.asyncio
async def test_unknown_raw_block_is_not_cached(monkeypatch):
    calls = []
    payloads = {
        "/PublicBlocks": [{"code": "government", "name": "Правительство"}],
        "/DocumentTypes": [{"id": "doc-type-id", "name": "Федеральный закон"}],
        "/Documents": {"items": []},
    }
    monkeypatch.setattr(
        pravo_module.httpx,
        "AsyncClient",
        _fake_async_client(calls, payloads),
    )

    await PravoGovRuAPIPlugin().execute(
        "search_documents",
        helper=None,
        query="тест",
        block="unknown-raw-block",
        document_type="Федеральный закон",
    )

    assert all("unknown-raw-block" not in key for key in PravoGovRuAPIPlugin._reference_cache)


@pytest.mark.asyncio
async def test_reference_cache_ttl_and_size_limit(monkeypatch):
    calls = []
    payloads = {
        "/DocumentTypes": [{"id": "doc-type-id", "name": "Федеральный закон"}],
        "/Documents": {"items": []},
    }
    monkeypatch.setattr(
        pravo_module.httpx,
        "AsyncClient",
        _fake_async_client(calls, payloads),
    )
    monkeypatch.setattr(PravoGovRuAPIPlugin, "REFERENCE_CACHE_TTL_SECONDS", 10.0)
    monkeypatch.setattr(PravoGovRuAPIPlugin, "REFERENCE_CACHE_MAX_ENTRIES", 2)

    now = 100.0
    monkeypatch.setattr(pravo_module.time, "monotonic", lambda: now)

    plugin = PravoGovRuAPIPlugin()
    await plugin.execute("search_documents", helper=None, document_type="Федеральный закон")
    # Second call within TTL hits cache
    await plugin.execute("search_documents", helper=None, document_type="Федеральный закон")
    doc_type_calls = [u for u, _ in calls if u.endswith("/DocumentTypes")]
    assert len(doc_type_calls) == 1

    # Advance past TTL -> refetches
    now = 120.0
    await plugin.execute("search_documents", helper=None, document_type="Федеральный закон")
    doc_type_calls = [u for u, _ in calls if u.endswith("/DocumentTypes")]
    assert len(doc_type_calls) == 2

    # Enforce max entries
    plugin._store_reference_cache("k1", [], 121.0)
    plugin._store_reference_cache("k2", [], 122.0)
    plugin._store_reference_cache("k3", [], 123.0)
    assert len(PravoGovRuAPIPlugin._reference_cache) == 2


@pytest.mark.asyncio
async def test_response_size_limit_rejects_large_payload(monkeypatch):
    class _LargeResponse:
        headers = {"content-length": str(PravoGovRuAPIPlugin.MAX_RESPONSE_BYTES + 1)}
        content = b"{}"

        def raise_for_status(self):
            return None

        def json(self):
            return {}

    class _LargeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None):
            return _LargeResponse()

    monkeypatch.setattr(pravo_module.httpx, "AsyncClient", _LargeClient)

    result = await PravoGovRuAPIPlugin().execute(
        "search_documents", helper=None, eo_number="0001202605020002"
    )
    assert "error" in result
    assert "exceeds" in result["error"]


@pytest.mark.asyncio
async def test_format_document_truncates_long_text(monkeypatch):
    long_text = "Я" * (PravoGovRuAPIPlugin.MAX_DOCUMENT_TEXT_CHARS + 500)
    calls = []
    payloads = {
        "/Document": {
            "complexName": "Длинный закон",
            "eoNumber": "0001202605020003",
            "text": long_text,
        }
    }
    monkeypatch.setattr(
        pravo_module.httpx,
        "AsyncClient",
        _fake_async_client(calls, payloads),
    )

    result = await PravoGovRuAPIPlugin().execute(
        "search_documents", helper=None, eo_number="0001202605020003"
    )

    assert len(result["result"]["text"]) == PravoGovRuAPIPlugin.MAX_DOCUMENT_TEXT_CHARS
    assert result["result"]["truncated"] is True
