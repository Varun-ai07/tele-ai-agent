"""The offline demo transcript."""

from __future__ import annotations

import io
from pathlib import Path

from tele_ai_agent.demo import run_demo


async def test_demo_prints_a_full_transcript(tmp_path: Path) -> None:
    out = io.StringIO()

    exit_code = await run_demo(out, state_dir=tmp_path)
    transcript = out.getvalue()

    assert exit_code == 0
    assert "tele-ai-agent offline demo" in transcript
    assert "[user 4242] /start" in transcript
    assert "[bot  4242] Hi!" in transcript
    assert "[user 4242] weather in London" in transcript
    assert "Weather in London:" in transcript
    assert "Stock lookup for 'AAPL' is not configured yet." in transcript
    assert "restart" in transcript
    # The second session must see the first session's turns.
    assert "user: hello there" in transcript
    assert "history the model received" in transcript


async def test_demo_does_not_touch_the_real_state_file(tmp_path: Path) -> None:
    state_dir = tmp_path / "demo"
    state_dir.mkdir()

    await run_demo(io.StringIO(), state_dir=state_dir)

    assert (state_dir / "state.sqlite3").exists()
