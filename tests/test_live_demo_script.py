"""The real-model demo script stays importable and its canned weather stays honest."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import httpx

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "live_demo.py"


def _load():
    spec = importlib.util.spec_from_file_location("live_demo_script", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_imports_and_parses_arguments() -> None:
    module = _load()

    args = module.build_parser().parse_args(["--model", "qwen2.5:0.5b", "--num-predict", "64"])

    assert args.model == "qwen2.5:0.5b"
    assert args.num_predict == 64
    assert args.max_history == 6


def test_canned_weather_answers_known_cities_only() -> None:
    module = _load()
    transport = module._weather_transport()

    url = "https://api.openweathermap.org/data/2.5/weather"
    known = transport.handle_request(httpx.Request("GET", url, params={"q": "Paris"}))
    unknown = transport.handle_request(httpx.Request("GET", url, params={"q": "Atlantis"}))

    assert known.status_code == 200
    assert unknown.status_code == 404


def test_demo_conversation_covers_routing_and_recall() -> None:
    module = _load()

    joined = " ".join(module.SESSION_ONE + module.SESSION_TWO).lower()
    assert "weather in paris" in joined
    assert "before the restart" in joined
