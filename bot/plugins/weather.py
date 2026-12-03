from datetime import datetime
from typing import Dict, List, Optional

import httpx

from .plugin import Plugin


class WeatherPlugin(Plugin):
    """
    A plugin to get the current weather and 7-day daily forecast for a location
    """

    has_dynamic_specs = True

    def get_source_name(self) -> str:
        return "OpenMeteo"

    async def _get_json(self, url: str, params: Optional[Dict] = None) -> Dict:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, params=params)
                response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return {"error": "Unexpected response format"}
            return data
        except httpx.TimeoutException as e:
            return {"error": f"Weather request timed out: {e}"}
        except httpx.HTTPStatusError as e:
            return {"error": f"Weather request failed: {e}"}
        except httpx.RequestError as e:
            return {"error": f"Weather request failed: {e}"}
        except ValueError as e:
            return {"error": f"Weather response JSON parse error: {e}"}

    def get_spec(self) -> List[Dict]:
        today = datetime.today().strftime("%A, %B %d, %Y")
        latitude_param = {
            "type": "string",
            "description": "Latitude of the location",
        }
        longitude_param = {
            "type": "string",
            "description": "Longitude of the location",
        }
        unit_param = {
            "type": "string",
            "enum": ["celsius", "fahrenheit"],
            "description": (
                "The temperature unit to use. "
                "Infer this from the provided location."
            ),
        }
        return [
            {
                "name": "get_current_weather",
                "description": (
                    "Get the current weather for a location using Open Meteo "
                    "APIs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "latitude": latitude_param,
                        "longitude": longitude_param,
                        "unit": unit_param,
                    },
                    "required": ["latitude", "longitude", "unit"],
                },
            },
            {
                "name": "get_forecast_weather",
                "description": (
                    "Get daily weather forecast for a location "
                    f"using Open Meteo APIs. Today is {today}"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "latitude": latitude_param,
                        "longitude": longitude_param,
                        "unit": unit_param,
                        "forecast_days": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 14,
                            "description": (
                                "The number of days to forecast, including "
                                "today. Default is 7. Max 14. Use 1 for "
                                "today, 2 for "
                                "today and tomorrow, and so on."
                            ),
                        },
                    },
                    "required": [
                        "latitude",
                        "longitude",
                        "unit",
                        "forecast_days",
                    ],
                },
            }
        ]

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        if function_name not in ("get_current_weather", "get_forecast_weather"):
            return {"error": f"Unknown function: {function_name}"}

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": kwargs["latitude"],
            "longitude": kwargs["longitude"],
            "temperature_unit": kwargs["unit"],
        }

        if function_name == "get_current_weather":
            params["current_weather"] = "true"
            return await self._get_json(url, params=params)

        params["daily"] = (
            "weathercode,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_mean"
        )
        params["forecast_days"] = kwargs["forecast_days"]
        params["timezone"] = "auto"

        response = await self._get_json(url, params=params)
        if "error" in response:
            return response

        daily = response.get("daily")
        if not isinstance(daily, dict):
            return {"error": "Weather response missing 'daily' forecast data"}

        times = daily.get("time")
        if not isinstance(times, list):
            return {"error": "Weather response missing 'daily.time' forecast data"}

        weathercodes = daily.get("weathercode") if isinstance(daily.get("weathercode"), list) else []
        temp_max = daily.get("temperature_2m_max") if isinstance(daily.get("temperature_2m_max"), list) else []
        temp_min = daily.get("temperature_2m_min") if isinstance(daily.get("temperature_2m_min"), list) else []
        precip = (
            daily.get("precipitation_probability_mean")
            if isinstance(daily.get("precipitation_probability_mean"), list)
            else []
        )

        results = {}
        for i, time_val in enumerate(times):
            try:
                date_label = datetime.strptime(
                    str(time_val),
                    "%Y-%m-%d",
                ).strftime("%A, %B %d, %Y")
            except (ValueError, TypeError):
                date_label = str(time_val)
            results[date_label] = {
                "weathercode": weathercodes[i] if i < len(weathercodes) else None,
                "temperature_2m_max": temp_max[i] if i < len(temp_max) else None,
                "temperature_2m_min": temp_min[i] if i < len(temp_min) else None,
                "precipitation_probability_mean": precip[i] if i < len(precip) else None,
            }
        return {
            "today": datetime.today().strftime("%A, %B %d, %Y"),
            "forecast": results,
        }
