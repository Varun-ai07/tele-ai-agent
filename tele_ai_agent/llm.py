"""Chat model access: the real Ollama model, behind a small interface."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

from tele_ai_agent.memory import ChatTurn

logger = logging.getLogger(__name__)

# Written for a small local model: short, one job per sentence, and honest about the
# fact that the weather and stock lookups live in code rather than in the model. The
# previous prompt told the model it could look things up, and a 0.5B model believed it
# and invented a forecast.
SYSTEM_PROMPT = (
    "You are tele-ai-agent, a small assistant chatting on Telegram. "
    "Reply in plain text, in at most three short sentences. "
    "You have no live data and cannot check weather or stock prices yourself. "
    "If asked about those, say so and tell the user to type 'weather in <city>' or "
    "'stock <SYMBOL>'. "
    "If you do not know something, say so instead of guessing."
)

HISTORY_KEY = "history"


class ChatModel(Protocol):
    """A conversational model that answers one turn at a time."""

    async def reply(self, history: Sequence[ChatTurn], user_input: str) -> str: ...


def _content_text(content: Any) -> str:
    """Flatten message content, which newer langchain versions may return as blocks."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts)


class OllamaChatModel:
    """Talks to an Ollama server through langchain-ollama, asynchronously."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        temperature: float,
        system_prompt: str = SYSTEM_PROMPT,
        num_predict: int = 512,
        async_client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        chat = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            # Bound the answer: a small model left alone will ramble past Telegram's limit.
            num_predict=num_predict,
            # Never probe the server at import time; a missing server is a request-time error.
            validate_model_on_init=False,
            async_client_kwargs=async_client_kwargs,
        )
        self._model = model
        self._chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", system_prompt),
                    MessagesPlaceholder(HISTORY_KEY),
                    ("human", "{input}"),
                ]
            )
            | chat
        )

    async def reply(self, history: Sequence[ChatTurn], user_input: str) -> str:
        """Send the stored history plus this message and return the reply text."""
        messages = [
            HumanMessage(content=turn.content)
            if turn.role == "user"
            else AIMessage(content=turn.content)
            for turn in history
        ]
        result = await self._chain.ainvoke({HISTORY_KEY: messages, "input": user_input})
        text = _content_text(result.content).strip()
        logger.debug(
            "model reply",
            extra={"model": self._model, "history_turns": len(messages), "reply_chars": len(text)},
        )
        return text
