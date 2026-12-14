"""Handler behaviour, driven through a real Application on a recording bot."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from tele_ai_agent.app import build_application
from tele_ai_agent.handlers import (
    EMPTY_REPLY_TEXT,
    HELP_TEXT,
    MODEL_UNAVAILABLE_TEXT,
    STOCK_USAGE_TEXT,
    TELEGRAM_MAX_CHARS,
    WEATHER_USAGE_TEXT,
    WELCOME_TEXT,
    Services,
    split_message,
)
from tele_ai_agent.llm import OllamaChatModel
from tele_ai_agent.memory import ChatTurn, SQLiteConversationStore
from tele_ai_agent.stubs import (
    RecordingBot,
    StubChatModel,
    StubWeatherClient,
    make_photo_update,
    make_update,
)
from tele_ai_agent.tools import UnconfiguredStockClient
from telegram.ext import Application

from tests.conftest import USER_ID, FailingChatModel, make_settings


async def test_start_greets_and_clears_history(send, store) -> None:
    await store.append(USER_ID, [ChatTurn("user", "old"), ChatTurn("assistant", "old reply")])

    replies = await send("/start")

    assert replies == [WELCOME_TEXT]
    assert await store.history(USER_ID, 10) == []


async def test_help_lists_commands(send) -> None:
    assert await send("/help") == [HELP_TEXT]


async def test_commands_are_not_stored_as_chat_history(send, store) -> None:
    await send("/help")
    assert await store.history(USER_ID, 10) == []


async def test_chat_is_answered_by_the_model(send, model) -> None:
    replies = await send("hello there")

    assert len(replies) == 1
    assert "hello there" in replies[0]
    assert model.calls[-1][1] == "hello there"


async def test_previous_turns_are_sent_to_the_model(send, model, store) -> None:
    await send("first question")
    await send("second question")

    history, user_input = model.calls[-1]

    assert user_input == "second question"
    assert [turn.role for turn in history] == ["user", "assistant"]
    assert history[0].content == "first question"
    assert len(await store.history(USER_ID, 10)) == 4


async def test_history_is_capped_by_the_configured_maximum(send, model, settings) -> None:
    for index in range(6):
        await send(f"message {index}")

    history, _ = model.calls[-1]

    assert len(history) == settings.max_history_messages


async def test_users_are_isolated(send, store) -> None:
    await send("alpha question", user_id=1)
    await send("beta question", user_id=2)

    assert next(t.content for t in await store.history(1, 10)) == "alpha question"
    assert next(t.content for t in await store.history(2, 10)) == "beta question"
    assert len(await store.history(1, 10)) == 2


async def test_weather_routing_reaches_the_client(send, weather) -> None:
    replies = await send("weather in London")

    assert weather.cities == ["London"]
    assert replies == ["Weather in London:\n- Condition: stub sky"]


async def test_weather_prefix_is_case_insensitive(send, weather) -> None:
    await send("Weather in New York")

    assert weather.cities == ["New York"]


async def test_weather_without_a_city_asks_for_one(send, weather) -> None:
    replies = await send("weather in")

    assert replies == [WEATHER_USAGE_TEXT]
    assert weather.cities == []


async def test_stock_routing_uses_the_last_word(send) -> None:
    assert await send("stock price of AAPL") == ["Stock lookup for 'AAPL' is not configured yet."]


async def test_stock_without_a_symbol_asks_for_one(send) -> None:
    assert await send("stock") == [STOCK_USAGE_TEXT]


async def test_model_failure_replies_with_a_friendly_error(
    tmp_path: Path, weather: StubWeatherClient
) -> None:
    settings = make_settings(tmp_path)
    store = SQLiteConversationStore(settings.state_db_path, max_turns_per_user=6)
    services = Services(
        settings=settings,
        llm=FailingChatModel(),
        weather=weather,
        stock=UnconfiguredStockClient(),
        store=store,
    )
    bot = RecordingBot()
    application = build_application(services, bot=bot)
    await application.initialize()
    try:
        await application.process_update(make_update("hello", bot, user_id=USER_ID))
        assert bot.sent_texts == [MODEL_UNAVAILABLE_TEXT]
        assert await store.history(USER_ID, 10) == []
    finally:
        await application.shutdown()


async def test_real_model_client_without_a_server_answers_with_the_friendly_error(
    tmp_path: Path,
) -> None:
    """The production wiring, pointed at a closed port, must not kill the handler."""
    settings = make_settings(tmp_path, ollama_base_url="http://127.0.0.1:9")
    store = SQLiteConversationStore(settings.state_db_path, max_turns_per_user=6)
    services = Services(
        settings=settings,
        llm=OllamaChatModel(
            model="llama3.2",
            base_url=settings.ollama_base_url,
            temperature=0.4,
        ),
        weather=StubWeatherClient(),
        stock=UnconfiguredStockClient(),
        store=store,
    )
    bot = RecordingBot()
    application = build_application(services, bot=bot)
    await application.initialize()
    try:
        await application.process_update(make_update("hello", bot, user_id=USER_ID))

        assert bot.sent_texts == [MODEL_UNAVAILABLE_TEXT]
        assert await store.history(USER_ID, 10) == []
    finally:
        await application.shutdown()


async def test_photo_message_is_ignored(app: Application, bot: RecordingBot) -> None:
    await app.process_update(make_photo_update(bot, user_id=USER_ID))

    assert bot.sent_texts == []


async def test_concurrent_messages_from_one_user_stay_ordered(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, max_history_messages=50)
    store = SQLiteConversationStore(settings.state_db_path, max_turns_per_user=50)
    services = Services(
        settings=settings,
        llm=StubChatModel(),
        weather=StubWeatherClient(),
        stock=UnconfiguredStockClient(),
        store=store,
    )
    bot = RecordingBot()
    application = build_application(services, bot=bot)
    await application.initialize()
    try:
        await asyncio.gather(
            *(
                application.process_update(
                    make_update(f"m{index}", bot, user_id=USER_ID, update_id=index)
                )
                for index in range(5)
            )
        )

        turns = await store.history(USER_ID, 100)
    finally:
        await application.shutdown()

    assert [turn.role for turn in turns] == ["user", "assistant"] * 5
    assert [turn.content for turn in turns if turn.role == "user"] == [f"m{i}" for i in range(5)]


async def test_state_survives_a_restart(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    model = StubChatModel()
    weather = StubWeatherClient()

    first_store = SQLiteConversationStore(settings.state_db_path, max_turns_per_user=6)
    first_services = Services(
        settings=settings,
        llm=model,
        weather=weather,
        stock=UnconfiguredStockClient(),
        store=first_store,
    )
    first_bot = RecordingBot()
    first_app = build_application(first_services, bot=first_bot)
    await first_app.initialize()
    await first_app.process_update(
        make_update("remember: my name is Varun", first_bot, user_id=USER_ID)
    )
    await first_app.shutdown()

    second_store = SQLiteConversationStore(settings.state_db_path, max_turns_per_user=6)
    second_services = Services(
        settings=settings,
        llm=model,
        weather=weather,
        stock=UnconfiguredStockClient(),
        store=second_store,
    )
    second_bot = RecordingBot()
    second_app = build_application(second_services, bot=second_bot)
    await second_app.initialize()
    try:
        await second_app.process_update(
            make_update("what is my name?", second_bot, user_id=USER_ID)
        )

        history, user_input = model.calls[-1]
        assert user_input == "what is my name?"
        assert [turn.role for turn in history] == ["user", "assistant"]
        assert history[0].content == "remember: my name is Varun"
    finally:
        await second_app.shutdown()


async def test_natural_language_weather_question_reaches_the_client(send, weather) -> None:
    replies = await send("what's the weather in Paris?")

    assert weather.cities == ["Paris"]
    assert replies == ["Weather in Paris:\n- Condition: stub sky"]


async def test_weather_answer_is_kept_in_the_conversation(send, store) -> None:
    await send("what's the weather in Paris?")

    turns = await store.history(USER_ID, 10)

    assert [turn.role for turn in turns] == ["user", "assistant"]
    assert turns[0].content == "what's the weather in Paris?"
    assert "Weather in Paris" in turns[1].content


async def test_follow_up_question_sees_the_weather_answer(send, model) -> None:
    await send("what's the weather in Paris?")
    await send("is that warm?")

    history, user_input = model.calls[-1]

    assert user_input == "is that warm?"
    assert [turn.role for turn in history] == ["user", "assistant"]
    assert "Weather in Paris" in history[1].content


async def test_typing_action_is_sent_while_thinking(send, bot) -> None:
    await send("hello there")

    assert [action for _chat_id, action in bot.actions] == ["typing"]


async def test_long_reply_is_split_into_telegram_sized_chunks(tmp_path: Path) -> None:
    class RamblingModel:
        async def reply(self, history, user_input):
            paragraph = "This is a long paragraph of rambling text. " * 60
            return "\n\n".join([paragraph.strip()] * 4)

    settings = make_settings(tmp_path)
    store = SQLiteConversationStore(settings.state_db_path, max_turns_per_user=6)
    services = Services(
        settings=settings,
        llm=RamblingModel(),
        weather=StubWeatherClient(),
        stock=UnconfiguredStockClient(),
        store=store,
    )
    bot = RecordingBot()
    application = build_application(services, bot=bot)
    await application.initialize()
    try:
        await application.process_update(make_update("tell me everything", bot, user_id=USER_ID))
        replies = bot.sent_texts
        stored = (await store.history(USER_ID, 10))[1].content
    finally:
        await application.shutdown()

    assert len(replies) > 1
    assert all(len(reply) <= TELEGRAM_MAX_CHARS for reply in replies)
    assert " ".join(" ".join(replies).split()) == " ".join(stored.split())


def test_split_message_keeps_short_text_whole() -> None:
    assert split_message("hello") == ["hello"]
    assert split_message("   ") == []


def test_split_message_hard_splits_a_single_huge_word() -> None:
    chunks = split_message("x" * 9000, limit=4096)

    assert [len(chunk) for chunk in chunks] == [4096, 4096, 808]


async def test_edited_message_is_not_answered_again(
    app: Application, bot: RecordingBot, store
) -> None:
    from tele_ai_agent.stubs import make_edited_update

    await app.process_update(make_update("hello there", bot, user_id=USER_ID))
    replies_after_first = len(bot.sent_texts)

    await app.process_update(
        make_edited_update("hello there, edited", bot, user_id=USER_ID, update_id=2)
    )

    assert len(bot.sent_texts) == replies_after_first
    assert [turn.role for turn in await store.history(USER_ID, 10)] == ["user", "assistant"]


async def test_channel_post_is_ignored(app: Application, bot: RecordingBot) -> None:
    from tele_ai_agent.stubs import make_channel_post

    await app.process_update(make_channel_post("hello channel", bot))

    assert bot.sent_texts == []


async def test_messages_from_other_bots_are_ignored(app: Application, bot: RecordingBot) -> None:
    await app.process_update(make_update("beep", bot, user_id=USER_ID, from_bot=True))

    assert bot.sent_texts == []


async def test_empty_model_reply_becomes_a_useful_message(tmp_path: Path) -> None:
    class EmptyModel:
        async def reply(self, history, user_input):
            return "   "

    settings = make_settings(tmp_path)
    store = SQLiteConversationStore(settings.state_db_path, max_turns_per_user=6)
    services = Services(
        settings=settings,
        llm=EmptyModel(),
        weather=StubWeatherClient(),
        stock=UnconfiguredStockClient(),
        store=store,
    )
    bot = RecordingBot()
    application = build_application(services, bot=bot)
    await application.initialize()
    try:
        await application.process_update(make_update("hello", bot, user_id=USER_ID))
        replies = bot.sent_texts
    finally:
        await application.shutdown()

    assert replies == [EMPTY_REPLY_TEXT]


async def test_a_broken_store_does_not_silence_the_bot(tmp_path: Path) -> None:
    class BrokenStore:
        async def history(self, user_id, limit):
            raise sqlite3.DatabaseError("file is not a database")

        async def append(self, user_id, turns):
            raise sqlite3.DatabaseError("file is not a database")

        async def reset(self, user_id):
            raise sqlite3.DatabaseError("file is not a database")

        async def aclose(self):
            return None

    settings = make_settings(tmp_path)
    services = Services(
        settings=settings,
        llm=StubChatModel(),
        weather=StubWeatherClient(),
        stock=UnconfiguredStockClient(),
        store=BrokenStore(),
    )
    bot = RecordingBot()
    application = build_application(services, bot=bot)
    await application.initialize()
    try:
        await application.process_update(make_update("hello", bot, user_id=USER_ID))
        chat_replies = list(bot.sent_texts)
        await application.process_update(make_update("/start", bot, user_id=USER_ID, update_id=2))
        start_replies = bot.sent_texts[len(chat_replies) :]
        await application.process_update(
            make_update("weather in London", bot, user_id=USER_ID, update_id=3)
        )
        weather_replies = bot.sent_texts[len(chat_replies) + len(start_replies) :]
    finally:
        await application.shutdown()

    assert len(chat_replies) == 1
    assert "hello" in chat_replies[0]
    assert start_replies == [WELCOME_TEXT]
    assert weather_replies == ["Weather in London:\n- Condition: stub sky"]
