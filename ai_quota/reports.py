"""Query layer for the report, events, and history CLI commands."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _iso(dt: datetime) -> str:
    """Format a datetime as ISO 8601 string."""
    return dt.isoformat()


def _since(days: int) -> datetime:
    """Return a UTC datetime *days* in the past from now."""
    return datetime.now(timezone.utc) - timedelta(days=days)


# ------------------------------------------------------------------
# Core query functions
# ------------------------------------------------------------------

def generate_report(
    storage: Any,
    days: int,
    provider: str | None = None,
    account: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate report for each (provider, account, window_key) in the period.

    Returns a list of dicts with fields:
        provider, account, window_key, completed_windows, peak_percent,
        avg_peak_per_window, limit_hit_count, underused_count, last_reset
    """
    since = _since(days)
    since_iso = _iso(since)

    # Build WHERE clause for scrapes query.
    scrape_clauses: list[str] = ["captured_at >= ?"]
    scrape_params: list[Any] = [since_iso]
    if provider is not None:
        scrape_clauses.append("provider = ?")
        scrape_params.append(provider)
    if account is not None:
        scrape_clauses.append("account = ?")
        scrape_params.append(account)

    scrape_where = " AND ".join(scrape_clauses)

    # Discover all (provider, account, window_key) combos with scrapes in period.
    conn = storage._conn  # noqa: SLF001
    combos = conn.execute(
        f"SELECT DISTINCT provider, account, window_key "  # noqa: S608
        f"FROM scrapes WHERE {scrape_where}",
        scrape_params,
    ).fetchall()

    results: list[dict[str, Any]] = []

    for combo in combos:
        p, a, wk = combo["provider"], combo["account"], combo["window_key"]

        # Peak percent across all scrapes in the period.
        peak_row = conn.execute(
            "SELECT MAX(percent_used) AS peak FROM scrapes "
            "WHERE provider = ? AND account = ? AND window_key = ? AND captured_at >= ?",
            (p, a, wk, since_iso),
        ).fetchone()
        peak_percent: int = int(peak_row["peak"]) if peak_row and peak_row["peak"] is not None else 0

        # Reset events in the period.
        reset_events = conn.execute(
            "SELECT occurred_at, peak_percent FROM events "
            "WHERE provider = ? AND account = ? AND window_key = ? "
            "AND event_type = 'reset' AND occurred_at >= ?",
            (p, a, wk, since_iso),
        ).fetchall()
        completed_windows = len(reset_events)

        avg_peak_per_window: float = 0.0
        if completed_windows > 0:
            peaks = [
                int(r["peak_percent"])
                for r in reset_events
                if r["peak_percent"] is not None
            ]
            avg_peak_per_window = sum(peaks) / len(peaks) if peaks else 0.0

        last_reset: str | None = None
        if reset_events:
            last_reset = max(r["occurred_at"] for r in reset_events)

        # Limit-hit count.
        limit_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM events "
            "WHERE provider = ? AND account = ? AND window_key = ? "
            "AND event_type = 'limit_hit' AND occurred_at >= ?",
            (p, a, wk, since_iso),
        ).fetchone()
        limit_hit_count: int = int(limit_row["cnt"])

        # Underused count.
        underused_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM events "
            "WHERE provider = ? AND account = ? AND window_key = ? "
            "AND event_type = 'underused_window' AND occurred_at >= ?",
            (p, a, wk, since_iso),
        ).fetchone()
        underused_count: int = int(underused_row["cnt"])

        results.append({
            "provider": p,
            "account": a,
            "window_key": wk,
            "completed_windows": completed_windows,
            "peak_percent": peak_percent,
            "avg_peak_per_window": round(avg_peak_per_window, 1),
            "limit_hit_count": limit_hit_count,
            "underused_count": underused_count,
            "last_reset": last_reset,
        })

    return results


def query_events(
    storage: Any,
    days: int,
    event_type: str | None = None,
    provider: str | None = None,
    account: str | None = None,
) -> list[dict[str, Any]]:
    """Chronological event log from the events table with optional filters.

    Returns events in ascending chronological order.
    """
    since = _since(days)
    events = storage.get_events(
        provider=provider,
        account=account,
        event_type=event_type,
        since=since,
    )
    # get_events returns DESC; reverse to chronological (ASC).
    events.reverse()
    return events


def query_history(
    storage: Any,
    provider: str,
    account: str,
    window_key: str,
    days: int,
) -> list[dict[str, Any]]:
    """Return scrape rows for a specific window: captured_at, percent_used, resets_at."""
    since = _since(days)
    rows = storage.get_scrapes_since(provider, account, window_key, since)
    # Trim to the columns the caller cares about.
    return [
        {
            "captured_at": r["captured_at"],
            "percent_used": r["percent_used"],
            "resets_at": r.get("resets_at", ""),
        }
        for r in rows
    ]


# ------------------------------------------------------------------
# Formatting helpers
# ------------------------------------------------------------------

def format_report_table(rows: list[dict[str, Any]]) -> str:
    """Render a human-readable table from ``generate_report`` output."""
    if not rows:
        return "No data for the requested period."

    headers = [
        "Provider",
        "Account",
        "Window",
        "Windows",
        "Peak%",
        "AvgPeak%",
        "LimitHits",
        "Underused",
        "LastReset",
    ]

    col_data: list[list[str]] = []
    for r in rows:
        last_reset_short = r["last_reset"][:16] if r["last_reset"] else "—"
        col_data.append([
            r["provider"],
            r["account"],
            r["window_key"],
            str(r["completed_windows"]),
            str(r["peak_percent"]),
            str(r["avg_peak_per_window"]),
            str(r["limit_hit_count"]),
            str(r["underused_count"]),
            last_reset_short,
        ])

    # Compute column widths.
    widths = [len(h) for h in headers]
    for row_vals in col_data:
        for i, val in enumerate(row_vals):
            widths[i] = max(widths[i], len(val))

    def _fmt_row(vals: list[str]) -> str:
        return "  ".join(v.ljust(widths[i]) for i, v in enumerate(vals))

    lines: list[str] = [_fmt_row(headers)]
    lines.append("  ".join("-" * w for w in widths))
    for row_vals in col_data:
        lines.append(_fmt_row(row_vals))

    return "\n".join(lines)


def format_events_table(rows: list[dict[str, Any]]) -> str:
    """Render a human-readable event log."""
    if not rows:
        return "No events for the requested period."

    headers = [
        "Time",
        "Type",
        "Provider",
        "Account",
        "Window",
        "Detail",
    ]

    col_data: list[list[str]] = []
    for r in rows:
        occurred = r.get("occurred_at", "")[:16]
        etype = r.get("event_type", "")
        detail = _event_detail(r)
        col_data.append([
            occurred,
            etype,
            r.get("provider", ""),
            r.get("account", ""),
            r.get("window_key", ""),
            detail,
        ])

    widths = [len(h) for h in headers]
    for row_vals in col_data:
        for i, val in enumerate(row_vals):
            widths[i] = max(widths[i], len(val))

    def _fmt_row(vals: list[str]) -> str:
        return "  ".join(v.ljust(widths[i]) for i, v in enumerate(vals))

    lines: list[str] = [_fmt_row(headers)]
    lines.append("  ".join("-" * w for w in widths))
    for row_vals in col_data:
        lines.append(_fmt_row(row_vals))

    return "\n".join(lines)


def _event_detail(event: dict[str, Any]) -> str:
    """Build a short detail string for a single event row."""
    etype = event.get("event_type", "")
    parts: list[str] = []
    if etype == "reset":
        peak = event.get("peak_percent")
        if peak is not None:
            parts.append(f"peak={peak}%")
    elif etype == "limit_hit":
        end = event.get("end_percent")
        if end is not None:
            parts.append(f"end={end}%")
    elif etype == "threshold_crossed":
        threshold = event.get("threshold")
        if threshold is not None:
            parts.append(f"threshold={threshold}%")
    elif etype == "underused_window":
        peak = event.get("peak_percent")
        if peak is not None:
            parts.append(f"peak={peak}%")

    meta = event.get("metadata")
    if meta and isinstance(meta, dict):
        gap = meta.get("gap")
        if gap:
            parts.append(f"gap={gap}")

    return ", ".join(parts) if parts else ""


def format_history_tsv(rows: list[dict[str, Any]]) -> str:
    """Render scrape history as tab-separated values."""
    if not rows:
        return "No history for the requested period."

    header = "captured_at\tpercent_used\tresets_at"
    lines: list[str] = [header]
    for r in rows:
        captured = r.get("captured_at", "")
        percent = str(r.get("percent_used", ""))
        resets = r.get("resets_at", "") or ""
        lines.append(f"{captured}\t{percent}\t{resets}")

    return "\n".join(lines)
