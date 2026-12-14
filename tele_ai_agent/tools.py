"""External lookups: weather is real, stock is still the original placeholder."""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
WEATHER_TIMEOUT_SECONDS = 10.0

WEATHER_NOT_CONFIGURED = "Weather API key not configured."
WEATHER_UNAVAILABLE = "Unable to fetch weather data right now."


class WeatherClient(Protocol):
    """Current conditions for a city, already formatted for the user."""

    async def current(self, city: str) -> str: ...


class StockClient(Protocol):
    """A quote for a ticker symbol, already formatted for the user."""

    async def price(self, symbol: str) -> str: ...


class OpenWeatherClient:
    """OpenWeatherMap current weather, over one short-lived async connection."""

    def __init__(
        self,
        api_key: str | None,
        *,
        timeout: float = WEATHER_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout
        self._transport = transport

    async def current(self, city: str) -> str:
        if not self._api_key:
            return WEATHER_NOT_CONFIGURED

        params = {"q": city, "appid": self._api_key, "units": "metric"}
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                response = await client.get(WEATHER_URL, params=params)
                response.raise_for_status()
                data = response.json()

            description = data["weather"][0]["description"]
            temperature = data["main"]["temp"]
            humidity = data["main"]["humidity"]
        except (httpx.HTTPError, ValueError, LookupError, TypeError) as exc:
            logger.warning(
                "weather lookup failed",
                extra={"city": city, "error": type(exc).__name__, "detail": str(exc)},
            )
            return WEATHER_UNAVAILABLE

        logger.info(
            "weather lookup ok",
            extra={"city": city, "status": response.status_code},
        )
        return (
            f"Weather in {city}:\n"
            f"- Condition: {description}\n"
            f"- Temperature: {temperature}°C\n"
            f"- Humidity: {humidity}%"
        )


class UnconfiguredStockClient:
    """The stock lookup was never implemented; it keeps saying so."""

    async def price(self, symbol: str) -> str:
        return f"Stock lookup for '{symbol.upper()}' is not configured yet."
