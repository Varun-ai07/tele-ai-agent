"""Telegram handlers: /start, /help and the message router."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field

from telegram import Message, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from tele_ai_agent.config import Settings
from tele_ai_agent.intents import parse_intent
from tele_ai_agent.llm import ChatModel
from tele_ai_agent.memory import ChatTurn, ConversationStore
from tele_ai_agent.tools import StockClient, WeatherClient

logger = logging.getLogger(__name__)

WELCOME_TEXT = (
    "Hi! I’m your AI assistant 🤖\n"
    "You can chat with me or ask things like:\n"
    "- Weather in London\n"
    "- Stock price of AAPL"
)

HELP_TEXT = (
    "Available commands:\n"
    "/start – Reset conversation\n"
    "/help – Show help\n\n"
    "You can also ask natural language questions."
)

MODEL_UNAVAILABLE_TEXT = "Sorry, the model is unavailable right now. Please try again."
EMPTY_REPLY_TEXT = "I don't have an answer for that one. Try asking in a different way?"

# Telegram would reject an empty message, so a blank model answer must become something.
ALLOWED_CHAT_TYPES = frozenset({"private", "group", "supergroup"})
WEATHER_USAGE_TEXT = "Which city? Try: weather in London"
STOCK_USAGE_TEXT = "Which symbol? Try: stock AAPL"

# Telegram rejects anything longer; a chatty model can easily produce more.
TELEGRAM_MAX_CHARS = 4096


class KeyedLock:
    """One lock per user, created on demand and dropped once nobody holds it."""

    def __init__(self) -> None:
        self._guard = asyncio.Lock()
        self._locks: dict[int, asyncio.Lock] = {}
        self._users: dict[int, int] = {}

    @asynccontextmanager
    async def hold(self, key: int) -> AsyncIterator[None]:
        async with self._guard:
            lock = self._locks.setdefault(key, asyncio.Lock())
            self._users[key] = self._users.get(key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            async with self._guard:
                remaining = self._users.get(key, 1) - 1
                if remaining > 0:
                    self._users[key] = remaining
                else:
                    self._users.pop(key, None)
                    self._locks.pop(key, None)


@dataclass(frozen=True, slots=True)
class Services:
    """Everything the handlers need, injected so tests can swap in fakes."""

    settings: Settings
    llm: ChatModel
    weather: WeatherClient
    stock: StockClient
    store: ConversationStore
    locks: KeyedLock = field(default_factory=KeyedLock)


def split_message(text: str, limit: int = TELEGRAM_MAX_CHARS) -> list[str]:
    """Split a reply into pieces Telegram will accept, preferring paragraph breaks."""
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []

    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = window.rfind("\n\n")
        if cut < limit // 2:
            cut = window.rfind("\n")
        if cut < limit // 2:
            cut = window.rfind(" ")
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return [chunk for chunk in chunks if chunk]


async def start(services: Services, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start: clear this user's history and greet them."""
    user = update.effective_user
    message = update.effective_message
    if user is None or message is None:
        return

    try:
        await services.store.reset(user.id)
    except Exception:
        # A broken state file should cost the user their history, not the greeting.
        logger.exception("could not reset history", extra={"user_id": user.id})
    logger.info("conversation reset", extra={"user_id": user.id})
    await _send(message, WELCOME_TEXT)


async def help_command(
    services: Services, update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """/help: the command list."""
    message = update.effective_message
    if message is None:
        return
    await _send(message, HELP_TEXT)


async def handle_message(
    services: Services, update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Route one text message to weather, stock or the model."""
    message = update.effective_message
    user = update.effective_user
    if message is None or user is None:
        return
    # A bot that answers other bots loops forever; a channel has nobody to answer.
    if user.is_bot or message.chat.type not in ALLOWED_CHAT_TYPES:
        logger.debug(
            "ignoring update",
            extra={"chat_type": message.chat.type, "from_bot": user.is_bot},
        )
        return

    text = (message.text or "").strip()
    if not text:
        return

    async with services.locks.hold(user.id):
        await _dispatch(services, message, user.id, text)


async def _dispatch(services: Services, message: Message, user_id: int, text: str) -> None:
    intent = parse_intent(text)
    logger.info("routing", extra={"user_id": user_id, "intent": intent.kind})

    await _typing(message)

    if intent.kind == "weather":
        reply = (
            WEATHER_USAGE_TEXT
            if not intent.argument
            else await services.weather.current(intent.argument)
        )
    elif intent.kind == "stock":
        reply = (
            STOCK_USAGE_TEXT if not intent.argument else await services.stock.price(intent.argument)
        )
    else:
        reply = await _ask_model(services, message, user_id, text)
        if reply is None:
            return

    await _send(message, reply)
    # Tool answers are part of the conversation: without them the next turn has no idea
    # what was just said, and the model invents a different answer.
    try:
        await services.store.append(
            user_id,
            [ChatTurn("user", text), ChatTurn("assistant", reply)],
        )
    except Exception:
        logger.exception("could not persist turn", extra={"user_id": user_id})


async def _ask_model(services: Services, message: Message, user_id: int, text: str) -> str | None:
    try:
        history = await services.store.history(user_id, services.settings.max_history_messages)
    except Exception:
        logger.exception("history unavailable, answering without it", extra={"user_id": user_id})
        history = []
    try:
        reply = await services.llm.reply(history, text)
    except Exception:
        logger.exception("chat completion failed", extra={"user_id": user_id})
        await _send(message, MODEL_UNAVAILABLE_TEXT)
        return None
    if not reply.strip():
        logger.warning("model returned an empty reply", extra={"user_id": user_id})
        reply = EMPTY_REPLY_TEXT
    logger.info(
        "chat reply ready",
        extra={"user_id": user_id, "history_turns": len(history), "reply_chars": len(reply)},
    )
    return reply


async def _typing(message: Message) -> None:
    """Show 'typing...' while the model thinks; never let it break a reply."""
    with suppress(TelegramError, AttributeError):
        await message.chat.send_action(ChatAction.TYPING)


async def _send(message: Message, text: str) -> None:
    for chunk in split_message(text):
        await message.reply_text(chunk)
