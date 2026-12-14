"""Shared fixtures: a real Application on a stub Bot, plus fakes for the model."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
from pathlib import Path
from typing import Any

import pytest
from tele_ai_agent.app import build_application
from tele_ai_agent.config import (
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_MAX_HISTORY_MESSAGES,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    Settings,
)
from tele_ai_agent.handlers import Services
from tele_ai_agent.memory import ChatTurn, SQLiteConversationStore
from tele_ai_agent.stubs import (
    RecordingBot,
    StubChatModel,
    StubWeatherClient,
    make_update,
)
from tele_ai_agent.tools import UnconfiguredStockClient
from telegram.ext import Application

USER_ID = 4242

Send = Callable[..., Coroutine[Any, Any, list[str]]]


class FailingChatModel:
    """Every call fails, to exercise the handler's error path."""

    async def reply(self, history: Sequence[ChatTurn], user_input: str) -> str:
        raise RuntimeError("ollama is unreachable")


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "telegram_bot_token": None,
        "weather_api_key": None,
        "ollama_base_url": DEFAULT_OLLAMA_BASE_URL,
        "ollama_model": DEFAULT_OLLAMA_MODEL,
        "llm_temperature": DEFAULT_LLM_TEMPERATURE,
        "ollama_num_predict": 512,
        "max_history_messages": DEFAULT_MAX_HISTORY_MESSAGES,
        "state_db_path": tmp_path / "state.sqlite3",
        "log_level": "INFO",
        "log_format": "text",
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def store(settings: Settings) -> SQLiteConversationStore:
    return SQLiteConversationStore(
        settings.state_db_path, max_turns_per_user=settings.max_history_messages
    )


@pytest.fixture
def model() -> StubChatModel:
    return StubChatModel()


@pytest.fixture
def weather() -> StubWeatherClient:
    return StubWeatherClient()


@pytest.fixture
def services(
    settings: Settings,
    store: SQLiteConversationStore,
    model: StubChatModel,
    weather: StubWeatherClient,
) -> Services:
    return Services(
        settings=settings,
        llm=model,
        weather=weather,
        stock=UnconfiguredStockClient(),
        store=store,
    )


@pytest.fixture
def bot() -> RecordingBot:
    return RecordingBot()


@pytest.fixture
async def app(services: Services, bot: RecordingBot) -> AsyncIterator[Application]:
    application = build_application(services, bot=bot)
    await application.initialize()
    yield application
    await application.shutdown()


@pytest.fixture
def send(app: Application, bot: RecordingBot) -> Send:
    """Feed one text message through the real dispatcher; return the replies."""

    async def _send(text: str, user_id: int = USER_ID, update_id: int = 1) -> list[str]:
        before = len(bot.sent)
        await app.process_update(make_update(text, bot, user_id=user_id, update_id=update_id))
        return [sent for _chat_id, sent in bot.sent[before:]]

    return _send
