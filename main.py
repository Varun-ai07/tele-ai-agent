"""Entry point.

python main.py            run the bot against Telegram
python main.py --check    validate config and wiring without contacting Telegram
python main.py --demo     replay a scripted conversation with every network edge stubbed
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

from tele_ai_agent.app import check, run
from tele_ai_agent.config import ConfigError, Settings
from tele_ai_agent.demo import run_demo
from tele_ai_agent.logging_setup import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ollama-powered Telegram assistant.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="validate config and handler wiring, then exit",
    )
    mode.add_argument(
        "--demo",
        action="store_true",
        help="replay a scripted conversation offline (no token, no model, no network)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.demo:
        return asyncio.run(run_demo())

    try:
        settings = Settings.from_env(require_token=not args.check)
        configure_logging(settings.log_level, settings.log_format)
        if args.check:
            return asyncio.run(check(settings))
        run(settings)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
