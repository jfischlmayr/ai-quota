"""Tests for the storage layer (SQLite + atomic JSON)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_quota.providers.base import QuotaWindow
from ai_quota.storage import Storage


@pytest.fixture()
def store(tmp_path: Path) -> Storage:
    db_path = tmp_path / "history.db"
    state_path = tmp_path / "state.json"
    return Storage(db_path, state_path)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _window(
    key: str = "session", percent: int = 50, label: str = "Session"
) -> QuotaWindow:
    return QuotaWindow(key=key, label=label, percent_used=percent)


# ── Test 1: create_tables ──────────────────────────────────────────


def test_create_tables(store: Storage) -> None:
    """Storage initialization should create the expected tables."""
    cursor = store._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = {row["name"] for row in cursor.fetchall()}
    assert "scrapes" in tables
    assert "scrape_attempts" in tables
    assert "events" in tables


# ── Test 2: record and query scrape ─────────────────────────────────


def test_record_and_query_scrape(store: Storage) -> None:
    """Record a scrape and retrieve it via get_last_successful_scrape."""
    now = _now()
    store.record_scrape(
        "claude", "personal",
        [_window("session", 42)],
        now,
    )

    row = store.get_last_successful_scrape("claude", "personal", "session")
    assert row is not None
    assert row["percent_used"] == 42
    assert row["window_key"] == "session"
    assert row["provider"] == "claude"
    assert row["account"] == "personal"


# ── Test 3: atomic JSON write ───────────────────────────────────────


def test_atomic_json_write(store: Storage) -> None:
    """write_state_json should produce a valid JSON file readable via read_state_json."""
    state = {"provider": "claude", "windows": {"session": 42}, "ts": "2026-05-18T12:00:00"}
    store.write_state_json(state)

    result = store.read_state_json()
    assert result is not None
    assert result["provider"] == "claude"
    assert result["windows"]["session"] == 42


# ── Test 4: crash safety ───────────────────────────────────────────


def test_json_write_crash_safety(store: Storage) -> None:
    """If a .tmp file exists from a failed write, the original state.json should be valid."""
    # Write initial valid state.
    original = {"version": 1, "status": "ok"}
    store.write_state_json(original)

    # Simulate a crashed write: create a corrupt .tmp file.
    tmp_file = store._state_json_path.with_suffix(".json.tmp")
    tmp_file.write_text("CORRUPT DATA {{{{")

    # The original state should still be readable.
    result = store.read_state_json()
    assert result is not None
    assert result["version"] == 1
    assert result["status"] == "ok"


# ── Test 5: consecutive failures ───────────────────────────────────


def test_consecutive_failures(store: Storage) -> None:
    """Record 3 failures -> get_consecutive_failures returns 3.  Then 1 success -> returns 0."""
    now = _now()

    for i in range(3):
        store.record_attempt(
            provider="claude",
            account="personal",
            started_at=now + timedelta(seconds=i),
            duration_ms=500,
            success=False,
            error="timeout",
        )

    assert store.get_consecutive_failures("claude", "personal") == 3

    # Record a success.
    store.record_attempt(
        provider="claude",
        account="personal",
        started_at=now + timedelta(seconds=10),
        duration_ms=800,
        success=True,
    )

    assert store.get_consecutive_failures("claude", "personal") == 0


# ── Test 6: launch count 24h ───────────────────────────────────────


def test_launch_count_24h(store: Storage) -> None:
    """Record multiple attempts and verify the 24h count."""
    now = _now()

    # 3 recent attempts.
    for i in range(3):
        store.record_attempt(
            provider="claude",
            account="personal",
            started_at=now - timedelta(minutes=i * 10),
            duration_ms=1000,
            success=True,
        )

    # 1 old attempt outside the 24h window.
    store.record_attempt(
        provider="claude",
        account="personal",
        started_at=now - timedelta(hours=25),
        duration_ms=1000,
        success=True,
    )

    count = store.get_launch_count_24h("claude", "personal")
    assert count == 3


def test_launch_count_24h_different_provider(store: Storage) -> None:
    """Attempts for a different provider should not be counted."""
    now = _now()

    store.record_attempt(
        provider="claude",
        account="personal",
        started_at=now,
        duration_ms=1000,
        success=True,
    )

    store.record_attempt(
        provider="codex",
        account="personal",
        started_at=now,
        duration_ms=1000,
        success=True,
    )

    assert store.get_launch_count_24h("claude", "personal") == 1
    assert store.get_launch_count_24h("codex", "personal") == 1
