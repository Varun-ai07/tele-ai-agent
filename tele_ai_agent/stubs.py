"""Offline fakes with no network access, used by ``--demo`` and by the tests.

Nothing here is imported by the running bot: it exists so the real handler wiring
can be exercised without a Telegram token, an Ollama server or a weather key.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from telegram import Bot, Message, Update, User

from tele_ai_agent.memory import ChatTurn

# A syntactically valid token that is never sent anywhere: it exists only so the
# stub Bot can be constructed.
FAKE_TELEGRAM_TOKEN = "123456:FAKE-TOKEN"


class StubChatModel:
    """Deterministic stand-in for the Ollama model; records what it was asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[ChatTurn], str]] = []

    async def reply(self, history: Sequence[ChatTurn], user_input: str) -> str:
        self.calls.append((list(history), user_input))
        return (
            f"[stub model] {len(history)} earlier message(s) of history; you said: {user_input!r}"
        )


class StubWeatherClient:
    """Canned weather replies; records the cities it was asked about."""

    def __init__(self, template: str = "Weather in {city}:\n- Condition: stub sky") -> None:
        self.cities: list[str] = []
        self._template = template

    async def current(self, city: str) -> str:
        self.cities.append(city)
        return self._template.format(city=city)


class RecordingBot(Bot):
    """A Bot that records replies instead of calling the Telegram API."""

    __slots__ = ("actions", "sent")

    def __init__(self) -> None:
        super().__init__(token=FAKE_TELEGRAM_TOKEN)
        object.__setattr__(self, "sent", [])
        object.__setattr__(self, "actions", [])

    @property
    def sent_texts(self) -> list[str]:
        """Every reply text, in order."""
        return [text for _chat_id, text in self.sent]

    async def get_me(self, *args: Any, **kwargs: Any) -> User:
        user = User(
            id=1,
            is_bot=True,
            first_name="tele-ai-agent",
            username="tele_ai_agent_stub",
        )
        object.__setattr__(self, "_bot_user", user)
        return user

    async def send_chat_action(self, chat_id: int | str, action: str, **kwargs: Any) -> bool:
        object.__setattr__(self, "actions", [*self.actions, (chat_id, action)])
        return True

    async def send_message(self, chat_id: int | str, text: str, **kwargs: Any) -> Message:
        self.sent.append((chat_id, text))
        return Message.de_json(
            {
                "message_id": len(self.sent),
                "date": 1_700_000_000,
                "chat": {"id": chat_id, "type": "private"},
                "text": text,
                "from": {"id": 1, "is_bot": True, "first_name": "tele-ai-agent"},
            },
            self,
        )


def make_update(
    text: str,
    bot: Bot,
    *,
    user_id: int = 4242,
    update_id: int = 1,
    message_id: int = 10,
    from_bot: bool = False,
) -> Update:
    """A private text message from ``user_id``, as Telegram would deliver it."""
    message: dict[str, Any] = {
        "message_id": message_id,
        "date": 1_700_000_000,
        "chat": {"id": user_id, "type": "private"},
        "from": {"id": user_id, "is_bot": from_bot, "first_name": "Varun"},
        "text": text,
    }
    if text.startswith("/"):
        # Telegram marks commands with an entity; filters.COMMAND relies on it.
        message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    return Update.de_json({"update_id": update_id, "message": message}, bot)


def make_photo_update(bot: Bot, *, user_id: int = 4242, update_id: int = 1) -> Update:
    """A photo message: no text, so the text handler must ignore it."""
    return Update.de_json(
        {
            "update_id": update_id,
            "message": {
                "message_id": 11,
                "date": 1_700_000_000,
                "chat": {"id": user_id, "type": "private"},
                "from": {"id": user_id, "is_bot": False, "first_name": "Varun"},
                "photo": [
                    {
                        "file_id": "stub-file-id",
                        "file_unique_id": "stub-unique-id",
                        "width": 90,
                        "height": 90,
                    }
                ],
            },
        },
        bot,
    )


def make_edited_update(
    text: str,
    bot: Bot,
    *,
    user_id: int = 4242,
    update_id: int = 1,
    message_id: int = 10,
) -> Update:
    """An edit of an earlier message."""
    return Update.de_json(
        {
            "update_id": update_id,
            "edited_message": {
                "message_id": message_id,
                "date": 1_700_000_000,
                "edit_date": 1_700_000_100,
                "chat": {"id": user_id, "type": "private"},
                "from": {"id": user_id, "is_bot": False, "first_name": "Varun"},
                "text": text,
            },
        },
        bot,
    )


def make_channel_post(text: str, bot: Bot, *, update_id: int = 1) -> Update:
    """A post in a channel the bot is in."""
    return Update.de_json(
        {
            "update_id": update_id,
            "channel_post": {
                "message_id": 12,
                "date": 1_700_000_000,
                "chat": {"id": -1001234567890, "type": "channel", "title": "Stub channel"},
                "text": text,
            },
        },
        bot,
    )
