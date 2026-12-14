"""Structured logging output."""

from __future__ import annotations

import io
import json
import logging

from tele_ai_agent.logging_setup import JsonFormatter, TextFormatter, configure_logging


def _record(**extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        name="tele_ai_agent.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="chat reply sent",
        args=(),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_formatter_emits_one_object_with_extras() -> None:
    payload = json.loads(JsonFormatter().format(_record(user_id=7, reply_chars=12)))

    assert payload["level"] == "INFO"
    assert payload["logger"] == "tele_ai_agent.test"
    assert payload["event"] == "chat reply sent"
    assert payload["user_id"] == 7
    assert payload["reply_chars"] == 12
    assert payload["ts"].startswith("20")


def test_json_formatter_keeps_tracebacks() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = _record()
        record.exc_info = sys.exc_info()

    payload = json.loads(JsonFormatter().format(record))

    assert "ValueError: boom" in payload["exc"]


def test_text_formatter_appends_extras() -> None:
    line = TextFormatter().format(_record(user_id=7))

    assert "chat reply sent" in line
    assert "user_id=7" in line


def test_configure_logging_installs_one_handler_and_quiets_httpx() -> None:
    stream = io.StringIO()

    configure_logging("DEBUG", "json", stream=stream)
    logging.getLogger("tele_ai_agent.test").info("hello", extra={"user_id": 1})

    root = logging.getLogger()
    assert len(root.handlers) == 1
    assert root.level == logging.DEBUG
    assert logging.getLogger("httpx").level == logging.WARNING
    assert json.loads(stream.getvalue().strip())["user_id"] == 1
