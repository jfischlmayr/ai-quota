"""Tests for event detection logic with synthetic data."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_quota.events import detect_events
from ai_quota.providers.base import QuotaWindow
from ai_quota.storage import Storage


@pytest.fixture()
def store(tmp_path: Path) -> Storage:
    """Create a fresh Storage backed by a temp DB."""
    db_path = tmp_path / "history.db"
    state_path = tmp_path / "state.json"
    return Storage(db_path, state_path)


def _window(key: str = "session", percent: int = 50, raw_text: str = "") -> QuotaWindow:
    return QuotaWindow(key=key, label=key, percent_used=percent, raw_text=raw_text)


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ── Test 1: first-ever scrape ──────────────────────────────────────


def test_first_ever_scrape_no_events(store: Storage) -> None:
    """The very first scrape should produce no events (nothing to compare against)."""
    now = _now()
    events = detect_events(
        storage=store,
        provider="claude",
        account="personal",
        windows=[_window("session", 42)],
        captured_at=now,
        notify_at_percent=[80, 95],
    )
    assert events == []


# ── Test 2: reset detection ────────────────────────────────────────


def test_reset_detection(store: Storage) -> None:
    """Previous at 87%, current at 2% -> should emit a 'reset' event."""
    now = _now()
    prev_time = now - timedelta(minutes=5)

    # Insert a previous scrape at 87%.
    store.record_scrape(
        "claude", "personal",
        [_window("session", 87)],
        prev_time,
    )

    events = detect_events(
        storage=store,
        provider="claude",
        account="personal",
        windows=[_window("session", 2)],
        captured_at=now,
        notify_at_percent=[80, 95],
    )

    resets = [e for e in events if e["event_type"] == "reset"]
    assert len(resets) == 1
    assert resets[0]["peak_percent"] == 87
    assert resets[0]["window_key"] == "session"


# ── Test 3: limit hit ─────────────────────────────────────────────


def test_limit_hit(store: Storage) -> None:
    """Previous at 95%, current at 100% -> should emit 'limit_hit'."""
    now = _now()
    prev_time = now - timedelta(minutes=5)

    store.record_scrape(
        "claude", "personal",
        [_window("session", 95)],
        prev_time,
    )

    events = detect_events(
        storage=store,
        provider="claude",
        account="personal",
        windows=[_window("session", 100)],
        captured_at=now,
        notify_at_percent=[80, 95],
    )

    limits = [e for e in events if e["event_type"] == "limit_hit"]
    assert len(limits) == 1
    assert limits[0]["end_percent"] == 100


# ── Test 4: threshold crossed ──────────────────────────────────────


def test_threshold_crossed(store: Storage) -> None:
    """Previous at 75%, current at 82%, thresholds [80, 95] -> ONE threshold_crossed at 80."""
    now = _now()
    prev_time = now - timedelta(minutes=5)

    store.record_scrape(
        "claude", "personal",
        [_window("session", 75)],
        prev_time,
    )

    events = detect_events(
        storage=store,
        provider="claude",
        account="personal",
        windows=[_window("session", 82)],
        captured_at=now,
        notify_at_percent=[80, 95],
    )

    thresholds = [e for e in events if e["event_type"] == "threshold_crossed"]
    assert len(thresholds) == 1
    assert thresholds[0]["threshold"] == 80


# ── Test 5: multiple thresholds ────────────────────────────────────


def test_multiple_thresholds_crossed(store: Storage) -> None:
    """Previous at 70%, current at 96%, thresholds [80, 95] -> TWO threshold_crossed events."""
    now = _now()
    prev_time = now - timedelta(minutes=5)

    store.record_scrape(
        "claude", "personal",
        [_window("session", 70)],
        prev_time,
    )

    events = detect_events(
        storage=store,
        provider="claude",
        account="personal",
        windows=[_window("session", 96)],
        captured_at=now,
        notify_at_percent=[80, 95],
    )

    thresholds = [e for e in events if e["event_type"] == "threshold_crossed"]
    assert len(thresholds) == 2
    crossed = sorted(e["threshold"] for e in thresholds)
    assert crossed == [80, 95]


# ── Test 6: underused reset ───────────────────────────────────────


def test_underused_reset(store: Storage) -> None:
    """Previous at 30%, peak was 30%, current at 2% -> reset AND underused_window.

    Reset requires prev_percent >= 30 and current_percent <= 5.
    Underused requires peak < underused_threshold.
    """
    now = _now()

    # Insert an earlier scrape establishing baseline.
    earlier_time = now - timedelta(minutes=10)
    store.record_scrape(
        "claude", "personal",
        [_window("session", 30)],
        earlier_time,
    )

    # Insert the most recent previous scrape at 30% (satisfies >= 30 guard).
    prev_time = now - timedelta(minutes=5)
    store.record_scrape(
        "claude", "personal",
        [_window("session", 30)],
        prev_time,
    )

    events = detect_events(
        storage=store,
        provider="claude",
        account="personal",
        windows=[_window("session", 2)],
        captured_at=now,
        notify_at_percent=[80, 95],
        underused_threshold=35,  # peak of 30 is below this threshold
    )

    types = [e["event_type"] for e in events]
    assert "reset" in types
    assert "underused_window" in types


# ── Test 7: stale gap ─────────────────────────────────────────────


def test_stale_gap_reset(store: Storage) -> None:
    """Previous scrape 2 hours ago (gap > 6x 300s), percent dropped -> reset with stale metadata."""
    now = _now()
    prev_time = now - timedelta(hours=2)  # 7200s >> 6*300=1800s

    store.record_scrape(
        "claude", "personal",
        [_window("session", 87)],
        prev_time,
    )

    events = detect_events(
        storage=store,
        provider="claude",
        account="personal",
        windows=[_window("session", 2)],
        captured_at=now,
        notify_at_percent=[80, 95],
        configured_interval_sec=300,
    )

    resets = [e for e in events if e["event_type"] == "reset"]
    assert len(resets) == 1
    assert resets[0]["metadata"] is not None
    assert resets[0]["metadata"].get("gap") == "stale"


# ── Test 8: no event on small increase ─────────────────────────────


def test_no_event_on_small_increase(store: Storage) -> None:
    """Previous at 5%, current at 8% -> should return empty list."""
    now = _now()
    prev_time = now - timedelta(minutes=5)

    store.record_scrape(
        "claude", "personal",
        [_window("session", 5)],
        prev_time,
    )

    events = detect_events(
        storage=store,
        provider="claude",
        account="personal",
        windows=[_window("session", 8)],
        captured_at=now,
        notify_at_percent=[80, 95],
    )

    assert events == []
