"""Event detection logic — runs after every successful scrape."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any

from ai_quota.providers.base import QuotaWindow

log = logging.getLogger(__name__)

# Known limit phrases (compiled once at import time).
_LIMIT_PHRASES: list[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"limit reached",
        r"rate limit",
        r"quota exceeded",
        r"usage limit",
    ]
]


def _iso(dt: datetime) -> str:
    """Format a datetime as ISO 8601 string."""
    return dt.isoformat()


def _parse_iso(s: str) -> datetime:
    """Parse an ISO 8601 string back to a datetime."""
    return datetime.fromisoformat(s)


def _midpoint(a: datetime, b: datetime) -> datetime:
    """Return the midpoint between two datetimes."""
    return a + (b - a) / 2


def _raw_text_has_limit_phrase(raw_text: str) -> bool:
    """Return True if *raw_text* matches any known limit phrase."""
    for pattern in _LIMIT_PHRASES:
        if pattern.search(raw_text):
            return True
    return False


def detect_events(
    storage: Any,  # Storage instance (not imported at module level)
    provider: str,
    account: str,
    windows: list[QuotaWindow],
    captured_at: datetime,
    notify_at_percent: list[int],
    underused_threshold: int = 30,
    configured_interval_sec: int = 300,
) -> list[dict[str, Any]]:
    """Compare new QuotaWindow data to the most recent prior value and emit events.

    Parameters
    ----------
    storage:
        A ``Storage`` instance used to query previous scrapes and events.
    provider:
        Provider name (e.g. ``"claude"``).
    account:
        Account name (e.g. ``"personal"``).
    windows:
        The list of ``QuotaWindow`` objects from the current scrape.
    captured_at:
        The datetime when the current scrape was captured.
    notify_at_percent:
        List of percentage thresholds (e.g. ``[80, 95]``) that trigger
        ``threshold_crossed`` events.
    underused_threshold:
        If the peak percent over a window is below this value when a reset
        occurs, an ``underused_window`` event is emitted alongside the reset.
    configured_interval_sec:
        The configured scrape interval in seconds; used to detect stale gaps.

    Returns
    -------
    list[dict]
        Event dicts ready for ``Storage.record_event()``.
    """
    events: list[dict[str, Any]] = []

    for window in windows:
        key = window.key
        current_percent = window.percent_used
        raw_text = window.raw_text

        # Fetch the most recent *successful* scrape for this window.
        prev = storage.get_last_successful_scrape(provider, account, key)
        if prev is None:
            # First-ever scrape for this (provider, account, window_key) — nothing to compare.
            log.debug(
                "First scrape for %s/%s/%s — no events emitted", provider, account, key
            )
            continue

        prev_percent: int = prev["percent_used"]
        prev_captured_at = _parse_iso(prev["captured_at"])

        gap_sec = (captured_at - prev_captured_at).total_seconds()
        stale = gap_sec > 6 * configured_interval_sec

        # --- reset ---
        if prev_percent >= 30 and current_percent <= 5:
            peak = storage.get_peak_since_last_reset(provider, account, key)
            metadata: dict[str, Any] | None = {"gap": "stale"} if stale else None

            midpoint = _midpoint(prev_captured_at, captured_at)

            reset_event: dict[str, Any] = {
                "provider": provider,
                "account": account,
                "window_key": key,
                "event_type": "reset",
                "occurred_at": _iso(midpoint),
                "detected_between_start": _iso(prev_captured_at),
                "detected_between_end": _iso(captured_at),
                "peak_percent": peak,
                "end_percent": None,
                "threshold": None,
                "metadata": metadata,
            }
            events.append(reset_event)
            log.info(
                "Reset detected for %s/%s/%s (peak=%d%%)", provider, account, key, peak
            )

            # --- underused_window (emitted at reset time) ---
            if peak < underused_threshold:
                underused_event: dict[str, Any] = {
                    "provider": provider,
                    "account": account,
                    "window_key": key,
                    "event_type": "underused_window",
                    "occurred_at": _iso(midpoint),
                    "detected_between_start": _iso(prev_captured_at),
                    "detected_between_end": _iso(captured_at),
                    "peak_percent": peak,
                    "end_percent": None,
                    "threshold": None,
                    "metadata": metadata,
                }
                events.append(underused_event)
                log.info(
                    "Underused window for %s/%s/%s (peak=%d%% < threshold=%d%%)",
                    provider,
                    account,
                    key,
                    peak,
                    underused_threshold,
                )

        # --- limit_hit ---
        limit_by_percent = prev_percent < 100 and current_percent >= 100
        limit_by_text = _raw_text_has_limit_phrase(raw_text)

        if limit_by_percent or limit_by_text:
            limit_event: dict[str, Any] = {
                "provider": provider,
                "account": account,
                "window_key": key,
                "event_type": "limit_hit",
                "occurred_at": _iso(captured_at),
                "detected_between_start": _iso(prev_captured_at),
                "detected_between_end": _iso(captured_at),
                "peak_percent": None,
                "end_percent": current_percent,
                "threshold": None,
                "metadata": None,
            }
            events.append(limit_event)
            log.info(
                "Limit hit for %s/%s/%s (percent=%d%%)",
                provider,
                account,
                key,
                current_percent,
            )

        # --- threshold_crossed ---
        for threshold in sorted(notify_at_percent):
            if prev_percent < threshold <= current_percent:
                threshold_event: dict[str, Any] = {
                    "provider": provider,
                    "account": account,
                    "window_key": key,
                    "event_type": "threshold_crossed",
                    "occurred_at": _iso(captured_at),
                    "detected_between_start": _iso(prev_captured_at),
                    "detected_between_end": _iso(captured_at),
                    "peak_percent": None,
                    "end_percent": None,
                    "threshold": threshold,
                    "metadata": None,
                }
                events.append(threshold_event)
                log.info(
                    "Threshold %d%% crossed for %s/%s/%s (prev=%d%% -> cur=%d%%)",
                    threshold,
                    provider,
                    account,
                    key,
                    prev_percent,
                    current_percent,
                )

    return events
