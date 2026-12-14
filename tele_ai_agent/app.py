"""Application wiring: build services, register handlers, poll Telegram."""

from __future__ import annotations

import logging
from functools import partial

from telegram import Bot, Update
from telegram.error import InvalidToken
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from tele_ai_agent.config import ConfigError, Settings
from tele_ai_agent.handlers import Services, handle_message, help_command, start
from tele_ai_agent.llm import OllamaChatModel
from tele_ai_agent.memory import SQLiteConversationStore
from tele_ai_agent.tools import OpenWeatherClient, UnconfiguredStockClient

logger = logging.getLogger(__name__)


def build_services(settings: Settings) -> Services:
    """Wire the real implementations together."""
    return Services(
        settings=settings,
        llm=OllamaChatModel(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            num_predict=settings.ollama_num_predict,
        ),
        weather=OpenWeatherClient(settings.weather_api_key),
        stock=UnconfiguredStockClient(),
        store=SQLiteConversationStore(
            settings.state_db_path,
            max_turns_per_user=settings.max_history_messages,
        ),
    )


def build_application(services: Services, *, bot: Bot | None = None) -> Application:
    """Register handlers on an Application.

    Pass ``bot`` to run without a Telegram token: the demo and the config check
    supply a recording stub, so nothing leaves the process.
    """
    builder = Application.builder()
    if bot is not None:
        builder = builder.bot(bot)
    elif services.settings.telegram_bot_token:
        builder = builder.token(services.settings.telegram_bot_token)
    else:
        raise ConfigError("TELEGRAM_BOT_TOKEN is not set; pass bot= to run without Telegram.")

    application = builder.post_shutdown(partial(_close_services, services)).build()
    application.add_handler(CommandHandler("start", partial(start, services)))
    application.add_handler(CommandHandler("help", partial(help_command, services)))
    # UpdateType.MESSAGE keeps edits and channel posts out: an edit used to produce a
    # second answer, and a channel post made the bot try to talk in a channel.
    application.add_handler(
        MessageHandler(
            filters.UpdateType.MESSAGE & filters.TEXT & ~filters.COMMAND,
            partial(handle_message, services),
        )
    )
    application.add_error_handler(_log_unhandled_error)
    return application


async def _close_services(services: Services, application: Application) -> None:
    await services.store.aclose()


async def _log_unhandled_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error(
        "unhandled handler error",
        exc_info=context.error,
        extra={"update": str(update)[:200]},
    )


def run(settings: Settings) -> None:
    """Start long polling until interrupted."""
    services = build_services(settings)
    application = build_application(services)
    logger.info(
        "starting long polling",
        extra={
            "model": settings.ollama_model,
            "ollama_base_url": settings.ollama_base_url,
            "state_db": str(settings.state_db_path),
            "weather": "on" if settings.weather_enabled else "off",
            "token": settings.masked_token,
        },
    )
    try:
        application.run_polling(allowed_updates=Update.ALL_TYPES)
    except InvalidToken as exc:
        raise ConfigError(
            "Telegram rejected TELEGRAM_BOT_TOKEN. Check the token from @BotFather in .env."
        ) from exc


async def check(settings: Settings) -> int:
    """Prove the wiring boots without a Telegram token or any network call."""
    from tele_ai_agent.stubs import RecordingBot

    services = build_services(settings)
    application = build_application(services, bot=RecordingBot())
    await application.initialize()
    try:
        handlers = [
            type(handler).__name__ for group in application.handlers.values() for handler in group
        ]
        print(
            "config ok: "
            f"model={settings.ollama_model} "
            f"ollama_base_url={settings.ollama_base_url} "
            f"token={settings.masked_token} "
            f"weather={'on' if settings.weather_enabled else 'off'} "
            f"max_history_messages={settings.max_history_messages} "
            f"state_db={settings.state_db_path}"
        )
        print(f"handlers registered: {handlers}")
        print(f"state store: {type(services.store).__name__} at {settings.state_db_path}")
        print("bot built and initialised with a stub Telegram bot: no network was used")
    finally:
        await application.shutdown()
    return 0
