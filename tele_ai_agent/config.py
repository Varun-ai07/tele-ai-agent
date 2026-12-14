"""Configuration read from the environment (and an optional ``.env`` file)."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

from dotenv import load_dotenv

LogFormat = Literal["text", "json"]

DEFAULT_OLLAMA_BASE_URL: Final[str] = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL: Final[str] = "llama3.2"
DEFAULT_LLM_TEMPERATURE: Final[float] = 0.4
DEFAULT_MAX_HISTORY_MESSAGES: Final[int] = 6
DEFAULT_OLLAMA_NUM_PREDICT: Final[int] = 512
DEFAULT_STATE_DB_PATH: Final[str] = "data/state.sqlite3"
DEFAULT_LOG_LEVEL: Final[str] = "INFO"
DEFAULT_LOG_FORMAT: Final[str] = "text"


class ConfigError(RuntimeError):
    """A required environment variable is missing or invalid."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Everything the bot needs to start, resolved once at boot."""

    telegram_bot_token: str | None
    weather_api_key: str | None
    ollama_base_url: str
    ollama_model: str
    llm_temperature: float
    ollama_num_predict: int
    max_history_messages: int
    state_db_path: Path
    log_level: str
    log_format: LogFormat

    @property
    def weather_enabled(self) -> bool:
        """Whether a weather API key is configured."""
        return bool(self.weather_api_key)

    @property
    def masked_token(self) -> str:
        """A log-safe rendering of the Telegram token."""
        if not self.telegram_bot_token:
            return "<unset>"
        return "***" + self.telegram_bot_token[-4:]

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        require_token: bool = True,
    ) -> Settings:
        """Build settings from ``env``, or from the process environment plus ``.env``."""
        if env is None:
            load_dotenv()
            env = os.environ

        token = _text(env, "TELEGRAM_BOT_TOKEN")
        if require_token and not token:
            raise ConfigError(
                "TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and fill it in, "
                "or run `python main.py --demo` to try the bot with no credentials."
            )

        log_format = _text_or(env, "LOG_FORMAT", DEFAULT_LOG_FORMAT).lower()
        if log_format not in ("text", "json"):
            raise ConfigError(f"LOG_FORMAT must be 'text' or 'json', got {log_format!r}")

        log_level = _text_or(env, "LOG_LEVEL", DEFAULT_LOG_LEVEL).upper()
        if log_level not in logging.getLevelNamesMapping():
            raise ConfigError(f"LOG_LEVEL is not a logging level name: {log_level!r}")

        base_url = _text_or(env, "OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        model = _text_or(env, "OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        db_path = _text_or(env, "STATE_DB_PATH", DEFAULT_STATE_DB_PATH)

        return cls(
            telegram_bot_token=token,
            weather_api_key=_text(env, "WEATHER_API_KEY"),
            ollama_base_url=base_url.rstrip("/"),
            ollama_model=model,
            llm_temperature=_float(
                env, "LLM_TEMPERATURE", DEFAULT_LLM_TEMPERATURE, low=0.0, high=2.0
            ),
            ollama_num_predict=_int(env, "OLLAMA_NUM_PREDICT", DEFAULT_OLLAMA_NUM_PREDICT, low=1),
            max_history_messages=_int(
                env, "MAX_HISTORY_MESSAGES", DEFAULT_MAX_HISTORY_MESSAGES, low=0
            ),
            state_db_path=Path(db_path).expanduser(),
            log_level=log_level,
            log_format=cast("LogFormat", log_format),
        )


def _text(env: Mapping[str, str], key: str, default: str | None = None) -> str | None:
    """Return a stripped value, treating blank as absent."""
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _text_or(env: Mapping[str, str], key: str, default: str) -> str:
    """Return a stripped value, falling back to a non-optional default."""
    return _text(env, key, default) or default


def _int(env: Mapping[str, str], key: str, default: int, *, low: int) -> int:
    raw = _text(env, key)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc
    if value < low:
        raise ConfigError(f"{key} must be at least {low}, got {value}")
    return value


def _float(env: Mapping[str, str], key: str, default: float, *, low: float, high: float) -> float:
    raw = _text(env, key)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be a number, got {raw!r}") from exc
    if not low <= value <= high:
        raise ConfigError(f"{key} must be between {low} and {high}, got {value}")
    return value
