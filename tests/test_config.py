"""Configuration parsing and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from tele_ai_agent.config import (
    DEFAULT_MAX_HISTORY_MESSAGES,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    ConfigError,
    Settings,
)


def test_defaults_when_nothing_is_set() -> None:
    settings = Settings.from_env({}, require_token=False)

    assert settings.telegram_bot_token is None
    assert settings.weather_api_key is None
    assert settings.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
    assert settings.ollama_model == DEFAULT_OLLAMA_MODEL
    assert settings.llm_temperature == 0.4
    assert settings.max_history_messages == DEFAULT_MAX_HISTORY_MESSAGES
    assert settings.ollama_num_predict == 512
    assert settings.state_db_path == Path("data/state.sqlite3")
    assert settings.log_level == "INFO"
    assert settings.log_format == "text"
    assert settings.weather_enabled is False


def test_reads_every_supported_variable() -> None:
    settings = Settings.from_env(
        {
            "TELEGRAM_BOT_TOKEN": "  123:abc  ",
            "WEATHER_API_KEY": "wk",
            "OLLAMA_BASE_URL": "http://box:11434/",
            "OLLAMA_MODEL": "llama3.2:3b",
            "LLM_TEMPERATURE": "0.9",
            "MAX_HISTORY_MESSAGES": "12",
            "OLLAMA_NUM_PREDICT": "256",
            "STATE_DB_PATH": "state/custom.sqlite3",
            "LOG_LEVEL": "debug",
            "LOG_FORMAT": "JSON",
        }
    )

    assert settings.telegram_bot_token == "123:abc"
    assert settings.ollama_base_url == "http://box:11434"
    assert settings.ollama_model == "llama3.2:3b"
    assert settings.llm_temperature == 0.9
    assert settings.max_history_messages == 12
    assert settings.ollama_num_predict == 256
    assert settings.state_db_path == Path("state/custom.sqlite3")
    assert settings.log_level == "DEBUG"
    assert settings.log_format == "json"
    assert settings.weather_enabled is True


def test_missing_token_is_rejected_by_default() -> None:
    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN is not set"):
        Settings.from_env({})


def test_blank_token_counts_as_missing() -> None:
    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN"):
        Settings.from_env({"TELEGRAM_BOT_TOKEN": "   "})


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"MAX_HISTORY_MESSAGES": "six"}, "must be an integer"),
        ({"MAX_HISTORY_MESSAGES": "-1"}, "at least 0"),
        ({"OLLAMA_NUM_PREDICT": "0"}, "at least 1"),
        ({"LLM_TEMPERATURE": "hot"}, "must be a number"),
        ({"LLM_TEMPERATURE": "3"}, "between 0.0 and 2.0"),
        ({"LOG_FORMAT": "xml"}, "LOG_FORMAT"),
        ({"LOG_LEVEL": "LOUD"}, "LOG_LEVEL"),
    ],
)
def test_invalid_values_are_rejected(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env, require_token=False)


def test_token_is_masked_for_logs() -> None:
    settings = Settings.from_env({"TELEGRAM_BOT_TOKEN": "123456:SECRET-ABCD"}, require_token=False)
    assert settings.masked_token == "***ABCD"
    assert settings.masked_token != settings.telegram_bot_token


def test_masked_token_when_unset() -> None:
    assert Settings.from_env({}, require_token=False).masked_token == "<unset>"


def test_state_path_expands_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = Settings.from_env({"STATE_DB_PATH": "~/state.sqlite3"}, require_token=False)
    assert settings.state_db_path == tmp_path / "state.sqlite3"
