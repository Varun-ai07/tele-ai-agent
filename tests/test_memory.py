"""Conversation storage: ordering, trimming, isolation, restarts, concurrency."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from tele_ai_agent.memory import ChatTurn, InMemoryConversationStore, SQLiteConversationStore


@pytest.mark.parametrize("kind", ["sqlite", "memory"])
async def test_append_and_read_back_in_order(kind: str, tmp_path: Path) -> None:
    store = (
        SQLiteConversationStore(tmp_path / "state.sqlite3", max_turns_per_user=10)
        if kind == "sqlite"
        else InMemoryConversationStore(max_turns_per_user=10)
    )
    await store.append(1, [ChatTurn("user", "hello"), ChatTurn("assistant", "hi")])
    await store.append(1, [ChatTurn("user", "again"), ChatTurn("assistant", "yes")])

    turns = await store.history(1, 10)

    assert [(t.role, t.content) for t in turns] == [
        ("user", "hello"),
        ("assistant", "hi"),
        ("user", "again"),
        ("assistant", "yes"),
    ]


@pytest.mark.parametrize("kind", ["sqlite", "memory"])
async def test_history_respects_limit(kind: str, tmp_path: Path) -> None:
    store = (
        SQLiteConversationStore(tmp_path / "state.sqlite3", max_turns_per_user=10)
        if kind == "sqlite"
        else InMemoryConversationStore(max_turns_per_user=10)
    )
    await store.append(1, [ChatTurn("user", f"m{i}") for i in range(6)])

    assert [t.content for t in await store.history(1, 2)] == ["m4", "m5"]
    assert await store.history(1, 0) == []


@pytest.mark.parametrize("kind", ["sqlite", "memory"])
async def test_reset_clears_only_that_user(kind: str, tmp_path: Path) -> None:
    store = (
        SQLiteConversationStore(tmp_path / "state.sqlite3", max_turns_per_user=10)
        if kind == "sqlite"
        else InMemoryConversationStore(max_turns_per_user=10)
    )
    await store.append(1, [ChatTurn("user", "one")])
    await store.append(2, [ChatTurn("user", "two")])

    await store.reset(1)

    assert await store.history(1, 10) == []
    assert [t.content for t in await store.history(2, 10)] == ["two"]


async def test_users_do_not_share_history(tmp_path: Path) -> None:
    store = SQLiteConversationStore(tmp_path / "state.sqlite3", max_turns_per_user=10)
    await store.append(1, [ChatTurn("user", "alpha")])
    await store.append(2, [ChatTurn("user", "beta")])

    assert [t.content for t in await store.history(1, 10)] == ["alpha"]
    assert [t.content for t in await store.history(2, 10)] == ["beta"]


async def test_old_rows_are_pruned_so_the_file_stays_bounded(tmp_path: Path) -> None:
    store = SQLiteConversationStore(tmp_path / "state.sqlite3", max_turns_per_user=4)
    for i in range(20):
        await store.append(1, [ChatTurn("user", f"m{i}"), ChatTurn("assistant", f"r{i}")])

    turns = await store.history(1, 100)

    assert len(turns) == 4
    assert [t.content for t in turns] == ["m18", "r18", "m19", "r19"]


async def test_state_survives_a_new_store_instance(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    first = SQLiteConversationStore(path, max_turns_per_user=10)
    await first.append(1, [ChatTurn("user", "remember me")])
    await first.aclose()

    second = SQLiteConversationStore(path, max_turns_per_user=10)
    assert [t.content for t in await second.history(1, 10)] == ["remember me"]
    await second.aclose()


async def test_concurrent_appends_are_serialised(tmp_path: Path) -> None:
    store = SQLiteConversationStore(tmp_path / "state.sqlite3", max_turns_per_user=100)

    await asyncio.gather(*(store.append(1, [ChatTurn("user", f"m{i}")]) for i in range(25)))

    turns = await store.history(1, 100)
    assert len(turns) == 25
    assert sorted(t.content for t in turns) == sorted(f"m{i}" for i in range(25))


async def test_close_releases_the_connection_and_reopens_lazily(tmp_path: Path) -> None:
    store = SQLiteConversationStore(tmp_path / "state.sqlite3", max_turns_per_user=10)
    await store.append(1, [ChatTurn("user", "hi")])
    assert store.closed is False

    await store.aclose()
    assert store.closed is True

    assert [t.content for t in await store.history(1, 10)] == ["hi"]
    assert store.closed is False


async def test_creates_missing_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "deeper" / "state.sqlite3"
    store = SQLiteConversationStore(path, max_turns_per_user=10)

    await store.append(1, [ChatTurn("user", "hi")])

    assert path.exists()
    await store.aclose()


async def test_empty_append_is_a_no_op(tmp_path: Path) -> None:
    store = SQLiteConversationStore(tmp_path / "state.sqlite3", max_turns_per_user=10)
    await store.append(1, [])

    assert await store.history(1, 10) == []
