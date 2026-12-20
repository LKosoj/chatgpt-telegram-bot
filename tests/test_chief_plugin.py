import asyncio
import json
import logging

import aiohttp
import pytest

from bot.plugins.chief import ChiefPlugin


class _FakeHTTPResponse:
    def __init__(self, payload):
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        return None

    async def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, payload):
        self.closed = False
        self.calls = []
        self._payload = payload

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({
            "url": url,
            "params": dict(params or {}),
            "headers": dict(headers or {}),
            "timeout": timeout,
        })
        return _FakeHTTPResponse(self._payload)

    async def close(self):
        self.closed = True


class _FakeHelper:
    def __init__(self, parse_reply):
        self.config = {"light_model": "cheap-model"}
        self.parse_reply = parse_reply
        self.enhance_in_flight = 0
        self.max_enhance_in_flight = 0

    async def ask(self, prompt, user_id, assistant_prompt=None, model=None, json_mode=False):
        if json_mode:
            return self.parse_reply, 10
        self.enhance_in_flight += 1
        self.max_enhance_in_flight = max(self.max_enhance_in_flight, self.enhance_in_flight)
        await asyncio.sleep(0.02)
        self.enhance_in_flight -= 1
        return "Совет шефа", 5


def test_chief_soft_init_without_credentials(monkeypatch):
    monkeypatch.delenv("EDAMAM_APP_ID", raising=False)
    monkeypatch.delenv("EDAMAM_APP_KEY", raising=False)

    plugin = ChiefPlugin()

    assert plugin.returns_untrusted_content is True
    assert plugin.MAX_CACHE_ENTRIES == 128
    assert plugin._api_timeout == 30
    assert plugin._has_credentials() is False
    assert plugin.get_spec() == []


def test_chief_spec_with_credentials(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()

    specs = {spec["name"]: spec for spec in plugin.get_spec()}
    assert "Edamam" in specs["get_recipe"]["description"]
    assert "does not query any product database" not in specs["get_recipe"]["description"]
    days_prop = specs["plan_menu"]["parameters"]["properties"]["days"]
    assert days_prop["minimum"] == 1
    assert days_prop["maximum"] == 14


@pytest.mark.asyncio
async def test_chief_execute_without_credentials_returns_error(monkeypatch):
    monkeypatch.delenv("EDAMAM_APP_ID", raising=False)
    monkeypatch.delenv("EDAMAM_APP_KEY", raising=False)
    plugin = ChiefPlugin()

    result = await plugin.execute("get_recipe", helper=None, query="pasta")
    assert "error" in result


def test_chief_cache_prunes_expired_and_enforces_max_entries(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()
    plugin.MAX_CACHE_ENTRIES = 3
    plugin._cache_timeout = 10

    now = 1000.0
    monkeypatch.setattr("bot.plugins.chief.time.time", lambda: now)
    plugin._cache_recipes("k1", [1])
    now = 1001.0
    plugin._cache_recipes("k2", [2])
    now = 1002.0
    plugin._cache_recipes("k3", [3])
    now = 1003.0
    plugin._cache_recipes("k4", [4])

    assert len(plugin._recipe_cache) == 3
    assert "k1" not in plugin._recipe_cache

    # Advance past TTL -> k2, k3, k4 expire
    now = 1020.0
    assert plugin._get_cached_recipes("k4") is None
    assert "k4" not in plugin._recipe_cache


@pytest.mark.asyncio
async def test_search_recipes_uses_ingredients_excluded_no_mutation_and_redacts_logs(
    monkeypatch, caplog
):
    monkeypatch.setenv("EDAMAM_APP_ID", "secret-app-id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "secret-app-key")
    plugin = ChiefPlugin()
    fake_session = _FakeSession({"hits": [{"recipe": {"label": "Dish", "url": "u", "ingredientLines": []}}]})
    plugin.session = fake_session

    dietary = ["vegan"]
    params = {
        "ingredients": ["tomato", "basil", "-garlic", "-onion"],
        "max_time": 30,
        "meal_type": "dinner",
        "dietary_restrictions": dietary,
        "health_filters": ["sugar-conscious"],
    }

    with caplog.at_level(logging.INFO):
        hits = await plugin._search_recipes(params)

    assert len(hits) == 1
    assert dietary == ["vegan"]  # input list must not be mutated
    sent = fake_session.calls[0]
    assert sent["params"]["q"] == "tomato basil"
    assert sent["params"]["excluded"] == ["garlic", "onion"]
    assert sent["params"]["health"] == ["vegan", "sugar-conscious"]
    assert isinstance(sent["timeout"], aiohttp.ClientTimeout)
    assert sent["timeout"].total == 30
    assert "secret-app-id" not in caplog.text
    assert "secret-app-key" not in caplog.text


@pytest.mark.asyncio
async def test_search_recipes_falls_back_to_healthy_when_only_excluded(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()
    fake_session = _FakeSession({"hits": [{"recipe": {"label": "Dish", "url": "u", "ingredientLines": []}}]})
    plugin.session = fake_session

    await plugin._search_recipes({"ingredients": ["-peanuts"], "max_time": 20, "meal_type": "other"})

    sent_params = fake_session.calls[0]["params"]
    assert sent_params["q"] == "healthy"
    assert sent_params["excluded"] == ["peanuts"]


@pytest.mark.asyncio
async def test_generate_daily_menu_does_not_accumulate_excluded_and_forwards_health_filters(
    monkeypatch,
):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()

    recorded_params = []

    async def _fake_search(params):
        recorded_params.append(params)
        return [{"recipe": {"label": f"R-{params['meal_type']}", "url": f"https://x/{params['meal_type']}", "ingredientLines": ["a"], "totalTime": 15}}]

    async def _fake_enhance(recipe, query, helper, user_id):
        return "tip", 1

    monkeypatch.setattr(plugin, "_search_recipes", _fake_search)
    monkeypatch.setattr(plugin, "_enhance_recipe", _fake_enhance)

    preferences = {
        "meal_types": ["breakfast", "lunch", "dinner"],
        "dietary_preferences": ["vegan"],
        "health_filters": ["pork-free"],
        "excluded_ingredients": ["milk"],
    }

    await plugin._generate_daily_menu(preferences, helper=None, user_id=1)

    assert len(recorded_params) == 3
    for p in recorded_params:
        assert p["ingredients"] == ["-milk"]
        assert p["health_filters"] == ["pork-free"]
        assert p["dietary_restrictions"] == ["vegan"]


@pytest.mark.asyncio
async def test_get_recipe_enhances_top_recipes_in_parallel(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()

    hits = [
        {"recipe": {"label": f"Dish {i}", "url": f"https://example.com/{i}", "ingredientLines": ["egg"], "totalTime": 10}}
        for i in range(3)
    ]

    async def _fake_search(_params):
        return hits

    monkeypatch.setattr(plugin, "_search_recipes", _fake_search)

    helper = _FakeHelper(
        json.dumps({
            "ingredients": ["egg"],
            "max_time": 20,
            "meal_type": "breakfast",
            "dietary_restrictions": [],
        })
    )

    result = await plugin.execute("get_recipe", helper=helper, query="омлет", user_id=1)

    assert "direct_result" in result
    assert helper.max_enhance_in_flight >= 2
    assert result["direct_result"]["kind"] == "text"


@pytest.mark.asyncio
async def test_get_recipe_sends_dish_photos_before_text(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()

    hits = [
        {"recipe": {"label": "Dish 0", "url": "https://example.com/0", "ingredientLines": ["egg"],
                    "totalTime": 10, "image": "https://img.example.com/0.jpg"}},
        {"recipe": {"label": "Dish 1", "url": "https://example.com/1", "ingredientLines": ["egg"],
                    "totalTime": 10}},
        {"recipe": {"label": "Dish 2", "url": "https://example.com/2", "ingredientLines": ["egg"],
                    "totalTime": 10, "image": "https://img.example.com/2.jpg"}},
    ]

    async def _fake_search(_params):
        return hits

    monkeypatch.setattr(plugin, "_search_recipes", _fake_search)
    helper = _FakeHelper(json.dumps({
        "ingredients": ["egg"],
        "max_time": 20,
        "meal_type": "breakfast",
        "dietary_restrictions": [],
    }))

    result = await plugin.execute("get_recipe", helper=helper, query="омлет", user_id=1)

    direct = result["direct_result"]
    assert direct["kind"] == "final"
    artifacts = direct["artifacts"]
    assert [a["kind"] for a in artifacts] == ["photo", "photo"]
    assert artifacts[0] == {
        "kind": "photo",
        "format": "url",
        "value": "https://img.example.com/0.jpg",
        "optional": True,
        "caption": "🍳 Dish 0",
    }
    assert artifacts[1]["value"] == "https://img.example.com/2.jpg"
    assert "Dish 1" in direct["text"]


@pytest.mark.asyncio
async def test_chief_does_not_leak_credentials_on_http_response_error(monkeypatch, caplog):
    monkeypatch.setenv("EDAMAM_APP_ID", "secret-edamam-id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "secret-edamam-key")
    plugin = ChiefPlugin()

    class _ErrorResponse:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def raise_for_status(self):
            req = aiohttp.RequestInfo(
                url=aiohttp.client.URL(
                    "https://api.edamam.com/api/recipes/v2?app_id=secret-edamam-id&app_key=secret-edamam-key"
                ),
                method="GET",
                headers={},
                real_url=aiohttp.client.URL(
                    "https://api.edamam.com/api/recipes/v2?app_id=secret-edamam-id&app_key=secret-edamam-key"
                ),
            )
            raise aiohttp.ClientResponseError(
                request_info=req,
                history=(),
                status=401,
                message="Unauthorized for secret-edamam-key",
            )

    class _ErrorSession:
        closed = False

        def get(self, *args, **kwargs):
            return _ErrorResponse()

    plugin.session = _ErrorSession()
    helper = _FakeHelper(
        json.dumps({
            "ingredients": ["egg"],
            "max_time": 20,
            "meal_type": "breakfast",
            "dietary_restrictions": [],
        })
    )

    with caplog.at_level(logging.ERROR):
        result = await plugin.execute("get_recipe", helper=helper, query="омлет", user_id=1)

    assert "error" in result
    assert "secret-edamam-id" not in result["error"]
    assert "secret-edamam-key" not in result["error"]
    assert "secret-edamam-id" not in caplog.text
    assert "secret-edamam-key" not in caplog.text
    assert "HTTP 401" in caplog.text


@pytest.mark.asyncio
async def test_search_recipes_does_not_fall_back_to_random_recipes(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()

    responses = [{"hits": []}, {"hits": []}]
    calls = []

    class _SeqSession:
        closed = False

        def get(self, url, params=None, headers=None, timeout=None):
            calls.append(dict(params or {}))
            return _FakeHTTPResponse(responses.pop(0))

    plugin.session = _SeqSession()

    hits = await plugin._search_recipes({
        "ingredients": ["chicken", "-peanuts", "-shellfish"],
        "max_time": 25,
        "meal_type": "dinner",
        "dietary_restrictions": ["dairy-free"],
    })

    assert hits == []
    assert len(calls) == 2
    assert all(call["q"] == "chicken" for call in calls)
    assert calls[1]["excluded"] == ["peanuts", "shellfish"]
    assert calls[1]["health"] == ["dairy-free"]


def test_rank_by_ingredients_drops_unrelated_and_sorts_by_matches():
    def hit(label, lines):
        return {"recipe": {"label": label, "ingredientLines": lines}}

    hits = [
        hit("Salad", ["2 tomatoes", "olive oil"]),
        hit("Potatoes", ["1 kg potatoes"]),
        hit("Turkey Bake", ["1 lb ground turkey", "3 potatoes", "1 cup sour cream"]),
    ]

    ranked = ChiefPlugin._rank_by_ingredients(
        hits, ["turkey", "potato", "sour cream", "-peanuts"]
    )

    assert [h["recipe"]["label"] for h in ranked] == ["Turkey Bake", "Potatoes"]


@pytest.mark.asyncio
async def test_get_recipe_lets_model_answer_when_no_recipe_matches(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()

    async def _fake_search(_params):
        return [{"recipe": {"label": "Salad", "url": "https://u", "ingredientLines": ["2 tomatoes"]}}]

    monkeypatch.setattr(plugin, "_search_recipes", _fake_search)
    helper = _FakeHelper(json.dumps({
        "ingredients": ["turkey", "potato"],
        "max_time": 60,
        "meal_type": "dinner",
        "dietary_restrictions": [],
    }))

    result = await plugin.execute("get_recipe", helper=helper, query="индейка с картошкой", user_id=1)

    assert "direct_result" not in result
    assert "Edamam" in result["result"]


@pytest.mark.asyncio
async def test_search_recipes_relaxes_time_and_meal_type(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()

    responses = [
        {"hits": []},
        {"hits": [{"recipe": {"label": "Turkey Bake", "url": "https://u", "ingredientLines": []}}]},
    ]
    calls = []

    class _SeqSession:
        closed = False

        def get(self, url, params=None, headers=None, timeout=None):
            calls.append(dict(params or {}))
            return _FakeHTTPResponse(responses.pop(0))

    plugin.session = _SeqSession()

    hits = await plugin._search_recipes({
        "ingredients": ["turkey", "potato"],
        "max_time": 90,
        "meal_type": "dinner",
        "dietary_restrictions": [],
    })

    assert hits[0]["recipe"]["label"] == "Turkey Bake"
    assert len(calls) == 2
    assert calls[0]["time"] == "1-90"
    assert calls[0]["mealType"] == "dinner"
    assert calls[1]["q"] == "turkey potato"
    assert "time" not in calls[1]
    assert "mealType" not in calls[1]


@pytest.mark.asyncio
async def test_execute_plan_menu_returns_formatted_direct_result(monkeypatch):
    monkeypatch.setenv("EDAMAM_APP_ID", "id")
    monkeypatch.setenv("EDAMAM_APP_KEY", "key")
    plugin = ChiefPlugin()

    async def _fake_search(params):
        return [{
            "recipe": {
                "label": f"Meal {params['meal_type']}",
                "url": f"https://example.com/{params['meal_type']}",
                "ingredientLines": ["oats"],
                "totalTime": 15,
            }
        }]

    monkeypatch.setattr(plugin, "_search_recipes", _fake_search)

    helper = _FakeHelper(
        json.dumps({
            "dietary_preferences": ["vegetarian"],
            "excluded_ingredients": ["nuts"],
            "meal_types": ["breakfast", "dinner"],
            "health_filters": ["sugar-conscious"],
        })
    )

    result = await plugin.execute("plan_menu", helper=helper, days=2, preferences="вегетарианское", user_id=42)

    assert "direct_result" in result
    assert result["direct_result"]["kind"] == "text"
    assert "День 1" in result["direct_result"]["value"]
    assert "День 2" in result["direct_result"]["value"]
    assert result["tokens_used"] > 0
