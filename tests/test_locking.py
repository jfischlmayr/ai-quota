"""Tests for file locking and min-interval enforcement."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_quota.locks import LockHeld, ProviderLock
from ai_quota.storage import Storage


# ── Lock tests ──────────────────────────────────────────────────────


def test_lock_exclusive(tmp_path: Path) -> None:
    """A second lock for the same provider while the first is held should raise LockHeld."""
    lock1 = ProviderLock("claude", tmp_path)
    with lock1:
        lock2 = ProviderLock("claude", tmp_path)
        with pytest.raises(LockHeld):
            lock2.__enter__()


def test_lock_different_providers(tmp_path: Path) -> None:
    """Locks for different providers should not conflict."""
    lock_claude = ProviderLock("claude", tmp_path)
    lock_codex = ProviderLock("codex", tmp_path)
    with lock_claude:
        with lock_codex:
            pass  # Both should succeed simultaneously.


def test_lock_release(tmp_path: Path) -> None:
    """After releasing a lock, a new lock for the same provider should succeed."""
    with ProviderLock("claude", tmp_path):
        pass  # Released on __exit__.

    # This must not raise.
    with ProviderLock("claude", tmp_path):
        pass


# ── Min-interval enforcement via Storage ────────────────────────────


def test_min_interval_enforcement(tmp_path: Path) -> None:
    """get_last_scrape_time should return a time within 4 minutes of a recent attempt."""
    db_path = tmp_path / "history.db"
    state_path = tmp_path / "state.json"
    storage = Storage(db_path, state_path)

    now = datetime.now(timezone.utc)

    storage.record_attempt(
        provider="claude",
        account="personal",
        started_at=now,
        duration_ms=1200,
        success=True,
    )

    last = storage.get_last_scrape_time("claude", "personal")
    assert last is not None

    # The returned time should be within 4 minutes of now, demonstrating the
    # scheduler would skip a new scrape if the min interval is 4 minutes.
    delta = abs((now - last).total_seconds())
    assert delta < 240, f"Expected last scrape time within 4 minutes, got delta={delta}s"
