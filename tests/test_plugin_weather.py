from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from bot.plugins.weather import WeatherPlugin


def _patch_async_client(monkeypatch, *, get_return=None, get_side_effect=None):
    client = MagicMock()
    client.get = AsyncMock(return_value=get_return, side_effect=get_side_effect)

    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=client)
    cm.__aexit__ = AsyncMock(return_value=False)

    monkeypatch.setattr("bot.plugins.weather.httpx.AsyncClient", MagicMock(return_value=cm))
    return client


def _make_response(json_data=None, json_side_effect=None, status_error=None):
    resp = MagicMock()
    if status_error is not None:
        resp.raise_for_status.side_effect = status_error
    else:
        resp.raise_for_status.return_value = None
    if json_side_effect is not None:
        resp.json.side_effect = json_side_effect
    else:
        resp.json.return_value = json_data
    return resp


def test_weather_plugin_metadata_and_specs():
    plugin = WeatherPlugin()
    assert plugin.has_dynamic_specs is True
    assert plugin.get_source_name() == "OpenMeteo"

    specs = plugin.get_spec()
    names = [s["name"] for s in specs]
    assert names == ["get_current_weather", "get_forecast_weather"]
    assert specs[0]["parameters"]["required"] == ["latitude", "longitude", "unit"]
    assert specs[1]["parameters"]["required"] == ["latitude", "longitude", "unit", "forecast_days"]
    assert specs[0]["parameters"]["properties"]["unit"]["enum"] == ["celsius", "fahrenheit"]


async def test_weather_unknown_function():
    plugin = WeatherPlugin()
    result = await plugin.execute("nonexistent", helper=None)
    assert result == {"error": "Unknown function: nonexistent"}


async def test_get_current_weather_success(monkeypatch):
    plugin = WeatherPlugin()
    payload = {"current_weather": {"temperature": 21.5, "windspeed": 10.2}}
    client = _patch_async_client(monkeypatch, get_return=_make_response(json_data=payload))

    result = await plugin.execute(
        "get_current_weather",
        helper=None,
        latitude="55.75",
        longitude="37.61",
        unit="celsius",
    )

    assert result == payload
    client.get.assert_awaited_once_with(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": "55.75",
            "longitude": "37.61",
            "temperature_unit": "celsius",
            "current_weather": "true",
        },
    )


async def test_get_forecast_weather_success_and_partial_arrays(monkeypatch):
    plugin = WeatherPlugin()
    payload = {
        "daily": {
            "time": ["2026-05-01", "not-a-date"],
            "weathercode": [3],
            "temperature_2m_max": [18.0, 20.5],
            "temperature_2m_min": [9.0],
            "precipitation_probability_mean": [15, 40],
        }
    }
    client = _patch_async_client(monkeypatch, get_return=_make_response(json_data=payload))

    result = await plugin.execute(
        "get_forecast_weather",
        helper=None,
        latitude="55.75",
        longitude="37.61",
        unit="celsius",
        forecast_days=2,
    )

    client.get.assert_awaited_once()
    call_params = client.get.await_args.kwargs["params"]
    assert call_params["forecast_days"] == 2
    assert call_params["timezone"] == "auto"

    assert "today" in result
    assert result["forecast"] == {
        "Friday, May 01, 2026": {
            "weathercode": 3,
            "temperature_2m_max": 18.0,
            "temperature_2m_min": 9.0,
            "precipitation_probability_mean": 15,
        },
        "not-a-date": {
            "weathercode": None,
            "temperature_2m_max": 20.5,
            "temperature_2m_min": None,
            "precipitation_probability_mean": 40,
        },
    }


@pytest.mark.parametrize(
    ("payload", "expected_substr"),
    [
        ({}, "missing 'daily'"),
        ({"daily": {"weathercode": [1]}}, "missing 'daily.time'"),
        ({"daily": {"time": "2026-05-01"}}, "missing 'daily.time'"),
    ],
)
async def test_get_forecast_weather_invalid_daily_payload(monkeypatch, payload, expected_substr):
    plugin = WeatherPlugin()
    _patch_async_client(monkeypatch, get_return=_make_response(json_data=payload))

    result = await plugin.execute(
        "get_forecast_weather",
        helper=None,
        latitude="55.75",
        longitude="37.61",
        unit="celsius",
        forecast_days=3,
    )

    assert "error" in result
    assert expected_substr in result["error"]


async def test_weather_timeout_error(monkeypatch):
    plugin = WeatherPlugin()
    _patch_async_client(monkeypatch, get_side_effect=httpx.ReadTimeout("timed out"))

    result = await plugin.execute(
        "get_current_weather",
        helper=None,
        latitude="55.75",
        longitude="37.61",
        unit="celsius",
    )

    assert "error" in result
    assert "timed out" in result["error"]


async def test_weather_http_status_error(monkeypatch):
    plugin = WeatherPlugin()
    request = httpx.Request("GET", "https://api.open-meteo.com/v1/forecast")
    response = httpx.Response(503, request=request)
    status_err = httpx.HTTPStatusError("service unavailable", request=request, response=response)
    _patch_async_client(monkeypatch, get_return=_make_response(status_error=status_err))

    result = await plugin.execute(
        "get_forecast_weather",
        helper=None,
        latitude="55.75",
        longitude="37.61",
        unit="fahrenheit",
        forecast_days=3,
    )

    assert "error" in result
    assert "Weather request failed" in result["error"]


async def test_weather_request_error(monkeypatch):
    plugin = WeatherPlugin()
    _patch_async_client(monkeypatch, get_side_effect=httpx.ConnectError("dns failure"))

    result = await plugin.execute(
        "get_current_weather",
        helper=None,
        latitude="0",
        longitude="0",
        unit="celsius",
    )

    assert "error" in result
    assert "Weather request failed" in result["error"]


async def test_weather_json_parse_error_and_non_dict(monkeypatch):
    plugin = WeatherPlugin()
    _patch_async_client(monkeypatch, get_return=_make_response(json_side_effect=ValueError("bad json")))
    res_json_err = await plugin.execute(
        "get_current_weather",
        helper=None,
        latitude="0",
        longitude="0",
        unit="celsius",
    )
    assert "JSON parse error" in res_json_err["error"]

    _patch_async_client(monkeypatch, get_return=_make_response(json_data=[1, 2, 3]))
    res_non_dict = await plugin.execute(
        "get_current_weather",
        helper=None,
        latitude="0",
        longitude="0",
        unit="celsius",
    )
    assert res_non_dict == {"error": "Unexpected response format"}
