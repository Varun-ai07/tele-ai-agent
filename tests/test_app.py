"""Application wiring: handler registration, token handling, shutdown cleanup."""

from __future__ import annotations

from pathlib import Path

import pytest
from tele_ai_agent.app import build_application, build_services, check
from tele_ai_agent.config import ConfigError
from tele_ai_agent.handlers import Services
from tele_ai_agent.memory import SQLiteConversationStore
from tele_ai_agent.stubs import RecordingBot
from tele_ai_agent.tools import UnconfiguredStockClient
from telegram.ext import CommandHandler, MessageHandler

from tests.conftest import make_settings


def test_requires_a_token_or_a_bot(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = Services(
        settings=settings,
        llm=object(),  # type: ignore[arg-type]
        weather=object(),  # type: ignore[arg-type]
        stock=UnconfiguredStockClient(),
        store=SQLiteConversationStore(tmp_path / "state.sqlite3"),
    )

    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN"):
        build_application(services)


async def test_registers_the_expected_handlers(services: Services, bot: RecordingBot) -> None:
    application = build_application(services, bot=bot)
    await application.initialize()
    try:
        handlers = application.handlers[0]
        commands = [h.commands for h in handlers if isinstance(h, CommandHandler)]
        assert commands == [frozenset({"start"}), frozenset({"help"})]
        assert any(isinstance(h, MessageHandler) for h in handlers)
    finally:
        await application.shutdown()


async def test_shutdown_closes_the_store(services: Services, bot: RecordingBot, store) -> None:
    application = build_application(services, bot=bot)
    await application.initialize()
    await application.shutdown()

    assert store.closed is True


async def test_build_services_uses_settings(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, ollama_model="llama3.2:1b", max_history_messages=4)

    services = build_services(settings)

    assert services.settings is settings
    assert isinstance(services.store, SQLiteConversationStore)
    assert services.store.path == settings.state_db_path
    await services.store.aclose()


async def test_check_mode_boots_without_network(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = make_settings(tmp_path, telegram_bot_token="123456:FAKE-TOKEN")

    exit_code = await check(settings)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "config ok" in captured.out
    assert "CommandHandler" in captured.out
    assert "***OKEN" in captured.out
    assert "123456:FAKE-TOKEN" not in captured.out


def test_run_reports_a_rejected_token_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tele_ai_agent.app import run
    from telegram.error import InvalidToken

    def explode(self: object, *args: object, **kwargs: object) -> None:
        raise InvalidToken("unauthorized")

    monkeypatch.setattr("telegram.ext.Application.run_polling", explode)
    settings = make_settings(tmp_path, telegram_bot_token="1:bad")

    with pytest.raises(ConfigError, match="rejected TELEGRAM_BOT_TOKEN"):
        run(settings)
