"""Weather and stock lookups, with the HTTP layer mocked."""

from __future__ import annotations

import json

import httpx
import pytest
from tele_ai_agent.tools import (
    WEATHER_NOT_CONFIGURED,
    WEATHER_UNAVAILABLE,
    OpenWeatherClient,
    UnconfiguredStockClient,
)

PAYLOAD = {
    "weather": [{"description": "light rain"}],
    "main": {"temp": 21.4, "humidity": 88},
}


def client_for(handler: httpx.MockTransport) -> OpenWeatherClient:  # type: ignore[valid-type]
    return OpenWeatherClient("test-key", transport=handler)


async def test_formats_the_reply_like_the_original() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=PAYLOAD)

    reply = await client_for(httpx.MockTransport(handler)).current("London")

    assert reply == (
        "Weather in London:\n- Condition: light rain\n- Temperature: 21.4°C\n- Humidity: 88%"
    )
    assert len(seen) == 1
    assert seen[0].url.params["q"] == "London"
    assert seen[0].url.params["units"] == "metric"
    assert seen[0].url.params["appid"] == "test-key"


async def test_city_is_url_encoded() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=PAYLOAD)

    await client_for(httpx.MockTransport(handler)).current("New York & Co")

    assert seen[0].url.params["q"] == "New York & Co"
    assert "New+York" in str(seen[0].url) or "New%20York" in str(seen[0].url)


async def test_missing_api_key_short_circuits() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("no request should be made without a key")

    client = OpenWeatherClient(None, transport=httpx.MockTransport(handler))
    assert await client.current("London") == WEATHER_NOT_CONFIGURED


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(401, json={"message": "Invalid API key"}),
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json={"unexpected": "shape"}),
        httpx.Response(200, json={"weather": []}),
    ],
)
async def test_bad_responses_are_reported_to_the_user(response: httpx.Response) -> None:
    reply = await client_for(httpx.MockTransport(lambda request: response)).current("London")
    assert reply == WEATHER_UNAVAILABLE


async def test_network_errors_are_reported_to_the_user() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    reply = await client_for(httpx.MockTransport(handler)).current("London")

    assert reply == WEATHER_UNAVAILABLE


async def test_weather_logs_the_failure(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    with caplog.at_level("WARNING", logger="tele_ai_agent.tools"):
        await client_for(httpx.MockTransport(handler)).current("London")

    assert "weather lookup failed" in caplog.text
    record = caplog.records[-1]
    assert record.city == "London"
    assert record.error == "HTTPStatusError"


async def test_successful_lookup_payload_shape_is_parsed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps(PAYLOAD).encode())

    reply = await client_for(httpx.MockTransport(handler)).current("Paris")

    assert reply.startswith("Weather in Paris:")


async def test_stock_lookup_still_says_it_is_unconfigured() -> None:
    assert await UnconfiguredStockClient().price("aapl") == (
        "Stock lookup for 'AAPL' is not configured yet."
    )
