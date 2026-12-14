"""Replay a scripted conversation with Telegram, the model and the weather stubbed.

This is the offline proof: the real Application, the real handlers and the real
SQLite store, with only the three network edges replaced by fakes. It runs twice
against the same database file to show that conversation state survives a restart.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import TextIO

from telegram.ext import Application

from tele_ai_agent.app import build_application
from tele_ai_agent.config import (
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_MAX_HISTORY_MESSAGES,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    Settings,
)
from tele_ai_agent.handlers import Services
from tele_ai_agent.memory import SQLiteConversationStore
from tele_ai_agent.stubs import (
    RecordingBot,
    StubChatModel,
    StubWeatherClient,
    make_update,
)
from tele_ai_agent.tools import UnconfiguredStockClient

USER_ID = 4242
SESSION_ONE = ("/start", "hello there", "weather in London", "stock price of AAPL")
SESSION_TWO = ("what did I say earlier?", "/help")


def _settings(state_db: Path) -> Settings:
    return Settings(
        telegram_bot_token=None,
        weather_api_key=None,
        ollama_base_url=DEFAULT_OLLAMA_BASE_URL,
        ollama_model=DEFAULT_OLLAMA_MODEL,
        llm_temperature=DEFAULT_LLM_TEMPERATURE,
        ollama_num_predict=512,
        max_history_messages=DEFAULT_MAX_HISTORY_MESSAGES,
        state_db_path=state_db,
        log_level="INFO",
        log_format="text",
    )


async def _play(
    application: Application,
    bot: RecordingBot,
    messages: tuple[str, ...],
    out: TextIO,
) -> None:
    for index, text in enumerate(messages, start=1):
        before = len(bot.sent)
        await application.process_update(make_update(text, bot, user_id=USER_ID, update_id=index))
        print(f"[user {USER_ID}] {text}", file=out)
        for reply in [sent for _chat_id, sent in bot.sent[before:]]:
            print(f"[bot  {USER_ID}] {reply}", file=out)


async def run_demo(out: TextIO | None = None, *, state_dir: Path | None = None) -> int:
    """Run the offline demo and print a transcript. Returns a process exit code."""
    out = out or sys.stdout
    directory = state_dir or Path(tempfile.mkdtemp(prefix="tele-ai-agent-demo-"))
    state_db = directory / "state.sqlite3"

    model = StubChatModel()
    weather = StubWeatherClient()

    print("tele-ai-agent offline demo", file=out)
    print("  telegram: RecordingBot (no token, no network)", file=out)
    print("  model:    StubChatModel (no Ollama server)", file=out)
    print("  weather:  StubWeatherClient (no OpenWeatherMap call)", file=out)
    print(f"  state:    {state_db}", file=out)
    print("\n-- session 1 --", file=out)

    store = SQLiteConversationStore(state_db, max_turns_per_user=DEFAULT_MAX_HISTORY_MESSAGES)
    services = Services(
        settings=_settings(state_db),
        llm=model,
        weather=weather,
        stock=UnconfiguredStockClient(),
        store=store,
    )
    bot = RecordingBot()
    application = build_application(services, bot=bot)
    await application.initialize()
    await _play(application, bot, SESSION_ONE, out)
    await application.shutdown()

    print(
        "\n-- restart: new Application, new SQLite connection, same file --\n",
        file=out,
    )
    store = SQLiteConversationStore(state_db, max_turns_per_user=DEFAULT_MAX_HISTORY_MESSAGES)
    services = Services(
        settings=_settings(state_db),
        llm=model,
        weather=weather,
        stock=UnconfiguredStockClient(),
        store=store,
    )
    bot = RecordingBot()
    application = build_application(services, bot=bot)
    await application.initialize()
    await _play(application, bot, SESSION_TWO, out)
    await application.shutdown()

    history, user_input = model.calls[-1]
    print(f"\nhistory the model received for {user_input!r}:", file=out)
    for turn in history:
        print(f"  {turn.role}: {turn.content}", file=out)
    return 0
