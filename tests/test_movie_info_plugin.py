"""Tests for MovieInfoPlugin async httpx implementation and safeguards."""

import logging

import pytest

import bot.plugins.movie_info as movie_info
from bot.plugins.movie_info import MovieInfoPlugin


class FakeHelper:
    """Records ``ask()`` calls and replies with a canned response."""

    def __init__(self, reply="Рекомендую первый фильм."):
        self.reply = reply
        self.calls = []

    async def ask(self, prompt, chat_id):
        self.calls.append({"prompt": prompt, "chat_id": chat_id})
        return self.reply, 42


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _make_fake_async_client(calls, resolver):
    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            assert kwargs.get("timeout") == 10.0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None):
            params = dict(params or {})
            calls.append({"url": url, "params": params})
            return FakeResponse(resolver(url, params))

    return FakeAsyncClient


@pytest.fixture
def plugin(monkeypatch):
    monkeypatch.setenv("TMDB_API_KEY", "test-key")
    return MovieInfoPlugin()


def test_soft_init_and_empty_spec_without_api_key(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    p = MovieInfoPlugin()

    assert p.TMDB_API_KEY is None
    assert p.get_spec() == []


def test_spec_count_bounds(plugin):
    specs = {spec["name"]: spec for spec in plugin.get_spec()}
    for name in ("get_new_movies", "get_movie_recommendations"):
        count_prop = specs[name]["parameters"]["properties"]["count"]
        assert count_prop["minimum"] == 1
        assert count_prop["maximum"] == 20


@pytest.mark.asyncio
async def test_execute_without_api_key_returns_error(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    p = MovieInfoPlugin()

    result = await p.execute("get_new_movies", helper=None)
    assert "error" in result


@pytest.mark.asyncio
async def test_get_new_movies_uses_async_httpx(plugin, monkeypatch):
    calls = []
    monkeypatch.setattr(
        movie_info.httpx,
        "AsyncClient",
        _make_fake_async_client(calls, lambda _u, _p: {"results": [{"id": 1, "title": "Film"}]}),
    )

    result = await plugin.execute("get_new_movies", helper=None, genre=None, count=5)

    assert result["movies"] == [{"id": 1, "title": "Film"}]
    assert len(calls) == 1
    assert calls[0]["url"].endswith("/movie/now_playing")


@pytest.mark.asyncio
async def test_discover_movies_disables_adult_content(plugin, monkeypatch):
    calls = []
    monkeypatch.setattr(
        movie_info.httpx,
        "AsyncClient",
        _make_fake_async_client(calls, lambda _u, _p: {"results": []}),
    )

    await plugin._discover_movies(genre=None, count=5)

    assert len(calls) == 1
    assert calls[0]["params"]["include_adult"] == "false"


@pytest.mark.asyncio
async def test_recommendations_empty_movies_skips_llm(plugin, monkeypatch):
    calls = []
    monkeypatch.setattr(
        movie_info.httpx,
        "AsyncClient",
        _make_fake_async_client(calls, lambda _u, _p: {"results": []}),
    )
    helper = FakeHelper()

    result = await plugin.execute(
        "get_movie_recommendations", helper=helper, genre=None, count=5, user_id=77, chat_id=123
    )

    assert result["analyzed_movies"] == []
    assert result["tokens_used"] == 0
    assert helper.calls == []


@pytest.mark.asyncio
async def test_recommendations_deduplicates_truncates_reviews_and_prefers_user_id(
    plugin, monkeypatch, caplog
):
    calls = []
    long_review = "A" * 800
    many_reviews = [{"author": f"Critic {i}", "content": long_review} for i in range(10)]

    def _resolve(url, _params):
        if url.endswith("/movie/now_playing"):
            return {"results": [{"id": 1, "title": "Dup Movie", "genre_ids": [28]}]}
        if url.endswith("/discover/movie"):
            return {
                "results": [
                    {"id": 1, "title": "Dup Movie", "genre_ids": [28]},
                    {"id": 2, "title": "Second Movie", "genre_ids": [35]},
                ]
            }
        if url.endswith("/reviews"):
            return {"results": many_reviews}
        return {"overview": "Overview", "vote_average": 8.1, "release_date": "2026-01-15"}

    monkeypatch.setattr(
        movie_info.httpx,
        "AsyncClient",
        _make_fake_async_client(calls, _resolve),
    )

    helper = FakeHelper()
    with caplog.at_level(logging.INFO):
        result = await plugin.execute(
            "get_movie_recommendations",
            helper=helper,
            genre=None,
            count=5,
            user_id=777,
            chat_id=123,
        )

    assert len(result["analyzed_movies"]) == 2
    assert helper.calls[0]["chat_id"] == 777
    first_reviews = result["analyzed_movies"][0]["critic_reviews"].splitlines()
    assert len(first_reviews) == 6
    assert all(len(line) <= len("- Critic 9: ") + 500 for line in first_reviews)
    # Reviews text must not be dumped to INFO logs
    assert "Critic 0" not in caplog.text


@pytest.mark.asyncio
async def test_recommendations_falls_back_to_chat_id_when_user_id_missing(plugin, monkeypatch):
    calls = []

    def _resolve(url, _params):
        if url.endswith("/movie/now_playing"):
            return {"results": [{"id": 1, "title": "Movie", "genre_ids": []}]}
        if url.endswith("/discover/movie"):
            return {"results": []}
        if url.endswith("/reviews"):
            return {"results": []}
        return {"overview": "Overview", "vote_average": 7.5, "release_date": "2026-01-15"}

    monkeypatch.setattr(
        movie_info.httpx,
        "AsyncClient",
        _make_fake_async_client(calls, _resolve),
    )

    helper = FakeHelper()
    await plugin.execute("get_movie_recommendations", helper=helper, count=1, chat_id=555)

    assert helper.calls[0]["chat_id"] == 555


@pytest.mark.asyncio
async def test_http_status_error_does_not_leak_tmdb_api_key_in_logs(monkeypatch, caplog):
    monkeypatch.setenv("TMDB_API_KEY", "super-secret-tmdb-key")
    p = MovieInfoPlugin()

    class _ErrorClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None):
            req = movie_info.httpx.Request("GET", f"{url}?api_key=super-secret-tmdb-key")
            resp = movie_info.httpx.Response(401, request=req)
            raise movie_info.httpx.HTTPStatusError("401 Unauthorized", request=req, response=resp)

    monkeypatch.setattr(movie_info.httpx, "AsyncClient", _ErrorClient)

    with caplog.at_level(logging.ERROR):
        result = await p.execute("get_new_movies", helper=None, count=None)

    assert result["movies"] == []
    assert "super-secret-tmdb-key" not in caplog.text
    assert "HTTP 401" in caplog.text
