"""Message routing."""

from __future__ import annotations

import pytest
from tele_ai_agent.intents import parse_intent


@pytest.mark.parametrize(
    ("text", "kind", "argument"),
    [
        ("weather in London", "weather", "London"),
        ("Weather in London", "weather", "London"),
        ("WEATHER IN New York", "weather", "New York"),
        ("  weather in   Paris  ", "weather", "Paris"),
        ("weather in", "weather", ""),
        ("stock AAPL", "stock", "AAPL"),
        ("stock price of AAPL", "stock", "AAPL"),
        ("stock aapl", "stock", "aapl"),
        ("stock", "stock", ""),
        ("hello there", "chat", "hello there"),
        ("what is the weather in London?", "weather", "London"),
        ("what's the weather in Paris?", "weather", "Paris"),
        ("how is the weather like in New York today?", "weather", "New York"),
        ("Whats the weather in Mumbai right now", "weather", "Mumbai"),
        ("weather in Tokyo please", "weather", "Tokyo"),
        ("is the weather good in Chennai?", "weather", "Chennai"),
        ("weather", "weather", ""),
        ("what's the weather?", "weather", ""),
        ("how is the weather", "weather", ""),
        ("the weather is nice today", "chat", "the weather is nice today"),
        (
            "I read an article about weather patterns",
            "chat",
            "I read an article about weather patterns",
        ),
        ("stockmarket news", "stock", "news"),
        ("", "chat", ""),
    ],
)
def test_parse_intent(text: str, kind: str, argument: str) -> None:
    intent = parse_intent(text)
    assert intent.kind == kind
    assert intent.argument == argument
