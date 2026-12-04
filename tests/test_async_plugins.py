import asyncio
from datetime import datetime

import pytest

from bot.plugins import weather as weather_module
from bot.plugins.weather import WeatherPlugin


class FakeResponse:
    def __init__(self, payload=None, json_error=None):
        self.payload = payload
        self.json_error = json_error

    def json(self):
        if self.json_error:
            raise self.json_error
        return self.payload

    def raise_for_status(self):
        return None


def _fake_async_client(
    calls,
    payload=None,
    error=None,
    json_error=None,
    delay=0,
):
    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            assert kwargs.get("timeout") == 10.0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, **kwargs):
            calls.append((url, kwargs))
            if delay:
                await asyncio.sleep(delay)
            if error:
                raise error
            return FakeResponse(payload=payload, json_error=json_error)

    return FakeAsyncClient


def _patch_get(
    monkeypatch,
    module,
    calls,
    payload=None,
    error=None,
    json_error=None,
    delay=0,
):
    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        _fake_async_client(
            calls,
            payload=payload,
            error=error,
            json_error=json_error,
            delay=delay,
        ),
    )


def _network_error(module):
    return module.httpx.TimeoutException("timed out")


def _assert_controlled_error(result, expected_message):
    assert isinstance(result, dict)
    assert "Error" not in result
    error = result.get("error")
    assert error
    assert expected_message in error


SUCCESS_CASES = [
    pytest.param(
        weather_module,
        WeatherPlugin,
        "get_current_weather",
        {"latitude": "52.52", "longitude": "13.41", "unit": "celsius"},
        {"current_weather": {"temperature": 21.5}},
        {"current_weather": {"temperature": 21.5}},
        id="weather",
    ),
    pytest.param(
        weather_module,
        WeatherPlugin,
        "get_forecast_weather",
        {
            "latitude": "52.52",
            "longitude": "13.41",
            "unit": "celsius",
            "forecast_days": 1,
        },
        {
            "daily": {
                "time": ["2026-05-04"],
                "weathercode": [0],
                "temperature_2m_max": [20],
                "temperature_2m_min": [10],
                "precipitation_probability_mean": [5],
            }
        },
        {
            "today": datetime.today().strftime("%A, %B %d, %Y"),
            "forecast": {
                "Monday, May 04, 2026": {
                    "weathercode": 0,
                    "temperature_2m_max": 20,
                    "temperature_2m_min": 10,
                    "precipitation_probability_mean": 5,
                }
            },
        },
        id="weather-forecast",
    ),
]


ERROR_CASES = [
    pytest.param(
        weather_module,
        WeatherPlugin,
        "get_current_weather",
        {"latitude": "52.52", "longitude": "13.41", "unit": "celsius"},
        id="weather",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "module, plugin_cls, function_name, kwargs, payload, expected",
    SUCCESS_CASES,
)
async def test_async_http_plugins_use_mocked_successful_response(
    monkeypatch,
    module,
    plugin_cls,
    function_name,
    kwargs,
    payload,
    expected,
):
    calls = []
    _patch_get(monkeypatch, module, calls, payload=payload)

    result = await plugin_cls().execute(function_name, helper=None, **kwargs)

    assert result == expected
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "module, plugin_cls, function_name, kwargs",
    ERROR_CASES,
)
async def test_async_http_plugins_return_controlled_error_on_network_error(
    monkeypatch,
    module,
    plugin_cls,
    function_name,
    kwargs,
):
    calls = []
    _patch_get(monkeypatch, module, calls, error=_network_error(module))

    result = await plugin_cls().execute(function_name, helper=None, **kwargs)

    _assert_controlled_error(result, "timed out")
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "module, plugin_cls, function_name, kwargs",
    ERROR_CASES,
)
async def test_async_http_plugins_handle_json_parse_error_separately(
    monkeypatch,
    module,
    plugin_cls,
    function_name,
    kwargs,
):
    calls = []
    _patch_get(
        monkeypatch,
        module,
        calls,
        json_error=ValueError("invalid json"),
    )

    result = await plugin_cls().execute(function_name, helper=None, **kwargs)

    _assert_controlled_error(result, "invalid json")
    assert len(calls) == 1


NON_BLOCKING_CASES = [
    pytest.param(
        weather_module,
        WeatherPlugin,
        "get_current_weather",
        {"latitude": "52.52", "longitude": "13.41", "unit": "celsius"},
        {"current_weather": {"temperature": 21.5}},
        id="weather",
    ),
]


@pytest.mark.parametrize(
    "module, plugin_cls, function_name, kwargs, payload",
    NON_BLOCKING_CASES,
)
@pytest.mark.asyncio
async def test_slow_http_does_not_block_parallel_async_task(
    monkeypatch,
    module,
    plugin_cls,
    function_name,
    kwargs,
    payload,
):
    events = []
    calls = []
    _patch_get(monkeypatch, module, calls, payload=payload, delay=0.05)

    async def parallel_task():
        await asyncio.sleep(0.01)
        events.append("parallel")

    task = asyncio.create_task(parallel_task())
    await plugin_cls().execute(
        function_name,
        helper=None,
        **kwargs,
    )
    events.append("plugin_done")
    await task

    assert events == ["parallel", "plugin_done"]
    assert len(calls) == 1


def test_weather_spec_constraints_and_description():
    specs = {spec["name"]: spec for spec in WeatherPlugin().get_spec()}
    forecast_spec = specs["get_forecast_weather"]
    assert forecast_spec["description"] == (
        "Get daily weather forecast for a location using Open Meteo APIs."
    )
    assert "Today is " not in forecast_spec["description"]
    forecast_days = forecast_spec["parameters"]["properties"]["forecast_days"]
    assert forecast_days["minimum"] == 1
    assert forecast_days["maximum"] == 14


@pytest.mark.asyncio
async def test_weather_unknown_function_does_not_require_location_kwargs():
    result = await WeatherPlugin().execute("unknown_func", helper=None)
    assert "error" in result
    assert "Unknown function" in result["error"]


@pytest.mark.asyncio
async def test_weather_forecast_passes_params_without_trailing_comma(monkeypatch):
    calls = []
    payload = {
        "daily": {
            "time": ["2026-05-04"],
            "weathercode": [1],
            "temperature_2m_max": [18],
            "temperature_2m_min": [9],
            "precipitation_probability_mean": [15],
        }
    }
    _patch_get(monkeypatch, weather_module, calls, payload=payload)

    result = await WeatherPlugin().execute(
        "get_forecast_weather",
        helper=None,
        latitude="52.52",
        longitude="13.41",
        unit="celsius",
        forecast_days=3,
    )

    assert "forecast" in result
    url, kwargs = calls[0]
    assert url == "https://api.open-meteo.com/v1/forecast"
    params = kwargs["params"]
    assert params["latitude"] == "52.52"
    assert params["longitude"] == "13.41"
    assert params["temperature_unit"] == "celsius"
    assert params["forecast_days"] == 3
    assert params["timezone"] == "auto"
    assert not params["daily"].endswith(",")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"daily": "invalid"},
        {"daily": {"time": "not-a-list"}},
    ],
)
async def test_weather_forecast_handles_missing_daily_structure(monkeypatch, payload):
    calls = []
    _patch_get(monkeypatch, weather_module, calls, payload=payload)

    result = await WeatherPlugin().execute(
        "get_forecast_weather",
        helper=None,
        latitude="52.52",
        longitude="13.41",
        unit="celsius",
        forecast_days=1,
    )

    assert "error" in result


@pytest.mark.asyncio
async def test_weather_forecast_handles_short_arrays_and_bad_date(monkeypatch):
    calls = []
    payload = {
        "daily": {
            "time": ["2026-05-04", "not-a-date"],
            "weathercode": [0],
            "temperature_2m_max": [20],
            "temperature_2m_min": [],
        }
    }
    _patch_get(monkeypatch, weather_module, calls, payload=payload)

    result = await WeatherPlugin().execute(
        "get_forecast_weather",
        helper=None,
        latitude="52.52",
        longitude="13.41",
        unit="celsius",
        forecast_days=2,
    )

    assert result["forecast"]["Monday, May 04, 2026"] == {
        "weathercode": 0,
        "temperature_2m_max": 20,
        "temperature_2m_min": None,
        "precipitation_probability_mean": None,
    }
    assert result["forecast"]["not-a-date"] == {
        "weathercode": None,
        "temperature_2m_max": None,
        "temperature_2m_min": None,
        "precipitation_probability_mean": None,
    }


@pytest.mark.asyncio
async def test_weather_rejects_non_dict_json_response(monkeypatch):
    calls = []
    _patch_get(monkeypatch, weather_module, calls, payload=["unexpected", "list"])

    result = await WeatherPlugin().execute(
        "get_current_weather",
        helper=None,
        latitude="52.52",
        longitude="13.41",
        unit="celsius",
    )

    assert result == {"error": "Unexpected response format"}
