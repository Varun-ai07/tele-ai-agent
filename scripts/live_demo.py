"""Drive the bot through a conversation against a real Ollama model.

This is the honest end-to-end check: the real Application, the real handlers, the real
SQLite store and the real Ollama client. Two edges stay stubbed, and the transcript
says so at the top:

  * Telegram - updates are synthesised, because a bot token is not needed to test the
    handler wiring. Replies are captured instead of sent.
  * OpenWeatherMap - the HTTP response is canned, but it goes through the real
    ``OpenWeatherClient`` (URL, params, parsing, formatting, error handling).

Usage:
    python scripts/live_demo.py                        # uses OLLAMA_MODEL / llama3.2
    python scripts/live_demo.py --model qwen2.5:0.5b   # small box
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
import time
from pathlib import Path

import httpx
from telegram.ext import Application

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tele_ai_agent.app import build_application
from tele_ai_agent.config import Settings
from tele_ai_agent.handlers import Services
from tele_ai_agent.llm import OllamaChatModel
from tele_ai_agent.memory import SQLiteConversationStore
from tele_ai_agent.stubs import RecordingBot, make_update
from tele_ai_agent.tools import OpenWeatherClient, UnconfiguredStockClient

USER_ID = 4242

SESSION_ONE = (
    "hi, who are you?",
    "what's the weather in Paris?",
    "and what's the weather in Chennai?",
    "what was the humidity there?",
    "thanks, that's all for now",
)
SESSION_TWO = (
    "what did I ask you about before the restart?",
    "what can you do?",
)

# Canned OpenWeatherMap payloads, keyed by the city the real client asks about.
WEATHER_PAYLOADS = {
    "paris": {"weather": [{"description": "light rain"}], "main": {"temp": 11.2, "humidity": 87}},
    "chennai": {"weather": [{"description": "haze"}], "main": {"temp": 31.5, "humidity": 64}},
}


def _weather_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        city = request.url.params.get("q", "").lower()
        payload = WEATHER_PAYLOADS.get(city)
        if payload is None:
            return httpx.Response(404, json={"message": "city not found"})
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(handler)


def _settings(args: argparse.Namespace, state_db: Path) -> Settings:
    return Settings(
        telegram_bot_token=None,
        weather_api_key="demo-key",
        ollama_base_url=args.base_url,
        ollama_model=args.model,
        llm_temperature=args.temperature,
        ollama_num_predict=args.num_predict,
        max_history_messages=args.max_history,
        state_db_path=state_db,
        log_level="WARNING",
        log_format="text",
    )


def _services(settings: Settings, store: SQLiteConversationStore) -> Services:
    return Services(
        settings=settings,
        llm=OllamaChatModel(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            num_predict=settings.ollama_num_predict,
        ),
        weather=OpenWeatherClient(settings.weather_api_key, transport=_weather_transport()),
        stock=UnconfiguredStockClient(),
        store=store,
    )


async def _play(
    application: Application,
    bot: RecordingBot,
    messages: tuple[str, ...],
    *,
    update_offset: int = 0,
) -> None:
    for index, text in enumerate(messages, start=1):
        before = len(bot.sent)
        started = time.monotonic()
        await application.process_update(
            make_update(text, bot, user_id=USER_ID, update_id=update_offset + index)
        )
        elapsed = time.monotonic() - started
        print(f"\n[user {USER_ID}] {text}")
        for reply in [sent for _chat_id, sent in bot.sent[before:]]:
            print(f"[bot  {USER_ID}] {reply}")
        print(f"            ({elapsed:.1f}s)")


async def run(args: argparse.Namespace) -> int:
    directory = (
        Path(args.state_dir) if args.state_dir else Path(tempfile.mkdtemp(prefix="tele-ai-live-"))
    )
    state_db = directory / "state.sqlite3"
    settings = _settings(args, state_db)

    print("tele-ai-agent live demo")
    print(f"  model:    {settings.ollama_model} at {settings.ollama_base_url} (real inference)")
    print("  weather:  OpenWeatherClient with a canned HTTP response (real client code)")
    print("  telegram: RecordingBot, updates synthesised (no bot token)")
    print(f"  state:    {state_db}")

    print("\n-- session 1 --")
    store = SQLiteConversationStore(state_db, max_turns_per_user=settings.max_history_messages)
    bot = RecordingBot()
    application = build_application(_services(settings, store), bot=bot)
    await application.initialize()
    await _play(application, bot, SESSION_ONE)
    await application.shutdown()

    print("\n-- restart: new Application, new SQLite connection, same file --")
    store = SQLiteConversationStore(state_db, max_turns_per_user=settings.max_history_messages)
    bot = RecordingBot()
    application = build_application(_services(settings, store), bot=bot)
    await application.initialize()
    await _play(application, bot, SESSION_TWO, update_offset=len(SESSION_ONE))
    await application.shutdown()

    history = await store.history(USER_ID, settings.max_history_messages)
    print(f"\nconversation state after the restart ({len(history)} turns kept):")
    for turn in history:
        first_line = turn.content.splitlines()[0]
        print(f"  {turn.role:9s} {first_line[:100]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the bot against a real Ollama model.")
    parser.add_argument("--model", default="llama3.2", help="Ollama model name (default: llama3.2)")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama base URL")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--max-history", type=int, default=6)
    parser.add_argument("--state-dir", default=None, help="where to keep the SQLite file")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
