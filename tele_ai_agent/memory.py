"""Conversation history, kept in SQLite so it survives a restart."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

Role = Literal["user", "assistant"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS messages_user_id_id ON messages (user_id, id);
"""


@dataclass(frozen=True, slots=True)
class ChatTurn:
    """One message in a conversation."""

    role: Role
    content: str


@runtime_checkable
class ConversationStore(Protocol):
    """Per-user message history."""

    async def history(self, user_id: int, limit: int) -> list[ChatTurn]: ...

    async def append(self, user_id: int, turns: Sequence[ChatTurn]) -> None: ...

    async def reset(self, user_id: int) -> None: ...

    async def aclose(self) -> None: ...


class InMemoryConversationStore:
    """Process-local history: used by tests, forgotten on exit."""

    def __init__(self, *, max_turns_per_user: int = 6) -> None:
        self._turns: dict[int, list[ChatTurn]] = {}
        self._max_turns = max_turns_per_user
        self._lock = asyncio.Lock()

    async def history(self, user_id: int, limit: int) -> list[ChatTurn]:
        if limit <= 0:
            return []
        async with self._lock:
            return list(self._turns.get(user_id, []))[-limit:]

    async def append(self, user_id: int, turns: Sequence[ChatTurn]) -> None:
        if not turns:
            return
        async with self._lock:
            kept = self._turns.get(user_id, []) + list(turns)
            self._turns[user_id] = kept[-self._max_turns :] if self._max_turns > 0 else []

    async def reset(self, user_id: int) -> None:
        async with self._lock:
            self._turns.pop(user_id, None)

    async def aclose(self) -> None:
        async with self._lock:
            self._turns.clear()


class SQLiteConversationStore:
    """One row per message, pruned per user, safe to share across concurrent handlers.

    ``sqlite3`` is blocking, so every statement runs in a worker thread behind one
    lock; that keeps the event loop free and keeps concurrent writes serialised.
    """

    def __init__(self, path: Path | str, *, max_turns_per_user: int = 6) -> None:
        self._path = Path(path)
        self._max_turns = max(max_turns_per_user, 0)
        self._conn: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    @property
    def path(self) -> Path:
        """Where the history lives on disk."""
        return self._path

    @property
    def closed(self) -> bool:
        """Whether the database connection has been released."""
        return self._conn is None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(_SCHEMA)
            conn.commit()
            self._conn = conn
        return self._conn

    def _history_sync(self, user_id: int, limit: int) -> list[ChatTurn]:
        if limit <= 0:
            return []
        rows = (
            self._connect()
            .execute(
                "SELECT role, content FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            )
            .fetchall()
        )
        return [ChatTurn(role=role, content=content) for role, content in reversed(rows)]

    def _append_sync(self, user_id: int, turns: Sequence[ChatTurn]) -> None:
        conn = self._connect()
        with conn:
            conn.executemany(
                "INSERT INTO messages (user_id, role, content) VALUES (?, ?, ?)",
                [(user_id, turn.role, turn.content) for turn in turns],
            )
            conn.execute(
                "DELETE FROM messages WHERE user_id = ? AND id NOT IN "
                "(SELECT id FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?)",
                (user_id, user_id, self._max_turns),
            )

    def _reset_sync(self, user_id: int) -> None:
        conn = self._connect()
        with conn:
            conn.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))

    async def history(self, user_id: int, limit: int) -> list[ChatTurn]:
        async with self._lock:
            return await asyncio.to_thread(self._history_sync, user_id, limit)

    async def append(self, user_id: int, turns: Sequence[ChatTurn]) -> None:
        turns = list(turns)
        if not turns:
            return
        async with self._lock:
            await asyncio.to_thread(self._append_sync, user_id, turns)

    async def reset(self, user_id: int) -> None:
        async with self._lock:
            await asyncio.to_thread(self._reset_sync, user_id)

    async def aclose(self) -> None:
        async with self._lock:
            conn, self._conn = self._conn, None
            if conn is not None:
                await asyncio.to_thread(conn.close)
