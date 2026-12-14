"""Decide what a message is asking for.

The bot routes in code, not by letting the model choose a tool. That is what it has
always done. What changed: the weather route now also understands the way people
actually ask ("what's the weather in Paris?"), because a small local model would
otherwise invent a forecast instead of answering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

IntentKind = Literal["weather", "stock", "chat"]

WEATHER_PREFIX: Final[str] = "weather in"
STOCK_PREFIX: Final[str] = "stock"
BARE_WEATHER: Final[str] = "weather"
MAX_PLACE_CHARS: Final[int] = 60

# "what's the weather in Paris", "how is the weather like in New York today"
_WEATHER_QUESTION: Final[re.Pattern[str]] = re.compile(
    # "weather in Paris", "weather like in Paris", "weather good in Paris"
    r"\bweather\b[^?.!,;\n]{0,25}?\s(?:in|at|for)\s+(?P<place>[^?.!,;\n]+)",
    re.IGNORECASE,
)
_WEATHER_WORD: Final[re.Pattern[str]] = re.compile(r"\bweather\b", re.IGNORECASE)
# Only an actual question ("what's the weather", "is the weather good") earns the
# "which city?" reply; a passing mention ("the weather is nice") stays chat.
_QUESTION_HINT: Final[re.Pattern[str]] = re.compile(
    r"\?|^(?:what|what'?s|how|how'?s|is|are|will|any|weather)\b", re.IGNORECASE
)
# Trailing filler that is not part of a city name.
_TRAILING_FILLER: Final[re.Pattern[str]] = re.compile(
    r"(?:\s+(?:today|tonight|now|right\s+now|currently|at\s+the\s+moment|this\s+week|tomorrow|"
    r"this\s+morning|this\s+evening|please))+$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Intent:
    """A routed message: what to do, and with which argument."""

    kind: IntentKind
    argument: str = ""


def parse_intent(text: str) -> Intent:
    """Route ``text``, keeping the argument the user typed."""
    stripped = text.strip()
    if not stripped:
        return Intent("chat", "")
    lowered = stripped.lower()

    if lowered.startswith(WEATHER_PREFIX):
        # Slice the original text so the city keeps the user's capitalisation.
        return Intent("weather", _clean_place(stripped[len(WEATHER_PREFIX) :]))

    if lowered.startswith(STOCK_PREFIX):
        remainder = stripped[len(STOCK_PREFIX) :].strip()
        # "stock price of AAPL" -> "AAPL", matching the original behaviour.
        return Intent("stock", remainder.split()[-1] if remainder else "")

    weather = _parse_weather_question(stripped)
    if weather is not None:
        return weather

    return Intent("chat", stripped)


def _parse_weather_question(text: str) -> Intent | None:
    """Catch a weather question phrased in plain language, or None to fall through to chat."""
    if not _WEATHER_WORD.search(text):
        return None

    match = _WEATHER_QUESTION.search(text)
    if match is not None:
        place = _clean_place(match.group("place"))
        if place:
            return Intent("weather", place)

    if _QUESTION_HINT.search(text):
        # A weather question with no place we can look up: ask, instead of guessing.
        return Intent("weather", "")
    return None


def _clean_place(raw: str) -> str:
    """Trim punctuation, filler words and length from a place name."""
    place = raw.strip().strip(" ?.!,;:'\"")
    previous = None
    while previous != place:
        previous = place
        place = _TRAILING_FILLER.sub("", place).strip(" ?.!,;:'\"")
    if place.lower().startswith("the "):
        place = place[4:].strip()
    return place[:MAX_PLACE_CHARS].strip()
