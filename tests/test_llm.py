"""The model wrapper: message assembly, response flattening, offline stub."""

from __future__ import annotations

import json

import httpx
from tele_ai_agent.llm import SYSTEM_PROMPT, OllamaChatModel, _content_text
from tele_ai_agent.memory import ChatTurn
from tele_ai_agent.stubs import StubChatModel


def _ollama(reply: str = "stub reply", captured: list[dict[str, object]] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if captured is not None:
            captured.append(body)
        line = json.dumps(
            {
                "model": body["model"],
                "message": {"role": "assistant", "content": reply},
                "done": True,
            }
        )
        return httpx.Response(
            200, headers={"content-type": "application/x-ndjson"}, text=line + "\n"
        )

    return OllamaChatModel(
        model="llama3.2",
        base_url="http://localhost:11434",
        temperature=0.4,
        async_client_kwargs={"transport": httpx.MockTransport(handler)},
    )


async def test_sends_system_prompt_history_and_new_message() -> None:
    captured: list[dict[str, object]] = []
    model = _ollama(captured=captured)

    reply = await model.reply(
        [ChatTurn("user", "hi"), ChatTurn("assistant", "hello")],
        "how are you",
    )

    assert reply == "stub reply"
    messages = captured[0]["messages"]
    assert messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "how are you"},
    ]
    assert captured[0]["model"] == "llama3.2"
    assert captured[0]["options"]["num_predict"] == 512


async def test_empty_history_sends_no_history_messages() -> None:
    captured: list[dict[str, object]] = []
    await _ollama(captured=captured).reply([], "first ever message")

    assert [m["role"] for m in captured[0]["messages"]] == ["system", "user"]


async def test_reply_is_stripped() -> None:
    assert await _ollama(reply="  spaced  ").reply([], "hi") == "spaced"


def test_content_text_flattens_blocks() -> None:
    assert _content_text("plain") == "plain"
    assert _content_text(["a", "b"]) == "ab"
    assert _content_text([{"type": "text", "text": "hi"}, {"type": "image"}]) == "hi"
    assert _content_text([]) == ""


async def test_stub_model_reports_history_length_and_echoes_input() -> None:
    model = StubChatModel()

    reply = await model.reply([ChatTurn("user", "older")], "newest")

    assert reply == "[stub model] 1 earlier message(s) of history; you said: 'newest'"
    assert model.calls == [([ChatTurn("user", "older")], "newest")]
