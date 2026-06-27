"""Tests for report generation against known synthetic data."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from ai_quota.providers.base import QuotaWindow
from ai_quota.reports import generate_report, query_events, query_history
from ai_quota.storage import Storage


@pytest.fixture()
def store(tmp_path: Path) -> Storage:
    db_path = tmp_path / "history.db"
    state_path = tmp_path / "state.json"
    return Storage(db_path, state_path)


def _window(key: str = "session", percent: int = 50) -> QuotaWindow:
    return QuotaWindow(key=key, label=key, percent_used=percent)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _insert_scrapes_over_days(
    store: Storage,
    provider: str,
    account: str,
    window_key: str,
    days: int,
    percents: list[int] | None = None,
) -> None:
    """Insert one scrape per day for *days* days ending today."""
    now = _now()
    if percents is None:
        # Generate a simple rising pattern.
        percents = [min(100, i * 10 + 5) for i in range(days)]

    for i, pct in enumerate(percents):
        ts = now - timedelta(days=days - 1 - i, hours=6)
        store.record_scrape(
            provider, account,
            [_window(window_key, pct)],
            ts,
        )


def _insert_event(
    store: Storage,
    provider: str,
    account: str,
    window_key: str,
    event_type: str,
    occurred_at: datetime,
    peak_percent: int | None = None,
    end_percent: int | None = None,
    threshold: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    store.record_event({
        "provider": provider,
        "account": account,
        "window_key": window_key,
        "event_type": event_type,
        "occurred_at": occurred_at.isoformat(),
        "detected_between_start": (occurred_at - timedelta(minutes=5)).isoformat(),
        "detected_between_end": occurred_at.isoformat(),
        "peak_percent": peak_percent,
        "end_percent": end_percent,
        "threshold": threshold,
        "metadata": metadata,
    })


# ── Test 1: basic report ───────────────────────────────────────────


def test_report_basic(store: Storage) -> None:
    """Insert 7 days of scrapes, a few resets, a limit_hit. Verify report counts."""
    now = _now()

    # 7 days of scrapes: rising from 5 to 75.
    percents = [5, 15, 30, 45, 55, 65, 75]
    _insert_scrapes_over_days(store, "claude", "personal", "session", 7, percents)

    # Two reset events in the period.
    _insert_event(
        store, "claude", "personal", "session", "reset",
        occurred_at=now - timedelta(days=5),
        peak_percent=90,
    )
    _insert_event(
        store, "claude", "personal", "session", "reset",
        occurred_at=now - timedelta(days=2),
        peak_percent=85,
    )

    # One limit_hit event.
    _insert_event(
        store, "claude", "personal", "session", "limit_hit",
        occurred_at=now - timedelta(days=3),
        end_percent=100,
    )

    # Patch _since to use a fixed reference point so our data falls in range.
    report = generate_report(store, days=7)

    assert len(report) >= 1
    row = report[0]
    assert row["provider"] == "claude"
    assert row["account"] == "personal"
    assert row["window_key"] == "session"
    assert row["completed_windows"] == 2  # two reset events
    assert row["limit_hit_count"] == 1
    assert row["peak_percent"] == 75  # max percent across scrapes in period
    assert row["avg_peak_per_window"] == 87.5  # (90 + 85) / 2


# ── Test 2: events query ───────────────────────────────────────────


def test_events_query(store: Storage) -> None:
    """Insert events of different types. Query with filters. Verify."""
    now = _now()

    _insert_event(
        store, "claude", "personal", "session", "reset",
        occurred_at=now - timedelta(days=1),
        peak_percent=90,
    )
    _insert_event(
        store, "claude", "personal", "session", "limit_hit",
        occurred_at=now - timedelta(hours=12),
        end_percent=100,
    )
    _insert_event(
        store, "claude", "personal", "session", "threshold_crossed",
        occurred_at=now - timedelta(hours=6),
        threshold=80,
    )
    _insert_event(
        store, "codex", "work", "5h", "reset",
        occurred_at=now - timedelta(hours=3),
        peak_percent=70,
    )

    # All events within 7 days.
    all_events = query_events(store, days=7)
    assert len(all_events) == 4

    # Filter by event_type.
    resets = query_events(store, days=7, event_type="reset")
    assert len(resets) == 2

    # Filter by provider.
    codex_events = query_events(store, days=7, provider="codex")
    assert len(codex_events) == 1
    assert codex_events[0]["provider"] == "codex"

    # Chronological order (ASC).
    timestamps = [e["occurred_at"] for e in all_events]
    assert timestamps == sorted(timestamps)


# ── Test 3: history query ──────────────────────────────────────────


def test_history_query(store: Storage) -> None:
    """Insert scrapes over time. Query history. Verify chronological order and values."""
    now = _now()
    percents = [10, 25, 40, 55, 70]

    for i, pct in enumerate(percents):
        ts = now - timedelta(days=4 - i, hours=6)
        store.record_scrape(
            "claude", "personal",
            [_window("session", pct)],
            ts,
        )

    rows = query_history(store, "claude", "personal", "session", days=7)

    assert len(rows) == 5

    # Verify chronological order.
    timestamps = [r["captured_at"] for r in rows]
    assert timestamps == sorted(timestamps)

    # Verify values match what we inserted.
    actual_percents = [r["percent_used"] for r in rows]
    assert actual_percents == percents


def test_history_query_empty_window(store: Storage) -> None:
    """Querying a window with no data should return an empty list."""
    rows = query_history(store, "claude", "personal", "nonexistent", days=7)
    assert rows == []
