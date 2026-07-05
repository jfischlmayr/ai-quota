"""SQLite + atomic JSON state file storage layer."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ai_quota.providers.base import QuotaWindow

log = logging.getLogger(__name__)

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS scrapes (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    account TEXT NOT NULL,
    window_key TEXT NOT NULL,
    label TEXT,
    percent_used INTEGER,
    resets_at TEXT,
    captured_at TEXT NOT NULL,
    raw_text TEXT
);
CREATE INDEX IF NOT EXISTS idx_scrapes_lookup
    ON scrapes(provider, account, window_key, captured_at DESC);

CREATE TABLE IF NOT EXISTS scrape_attempts (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    account TEXT NOT NULL,
    started_at TEXT NOT NULL,
    duration_ms INTEGER,
    success INTEGER NOT NULL,
    error TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    account TEXT NOT NULL,
    window_key TEXT NOT NULL,
    event_type TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    detected_between_start TEXT,
    detected_between_end TEXT,
    peak_percent INTEGER,
    end_percent INTEGER,
    threshold INTEGER,
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_lookup
    ON events(provider, account, window_key, occurred_at DESC);
"""


def _iso(dt: datetime) -> str:
    """Format a datetime as ISO 8601 string."""
    return dt.isoformat()


def _parse_iso(s: str) -> datetime:
    """Parse an ISO 8601 string back to a datetime."""
    return datetime.fromisoformat(s)


def apply_result_to_state(
    state: dict[str, Any],
    provider: str,
    account: str,
    result: Any,  # ScrapeOk (duck-typed: .windows, .source, .fetched_at)
    captured_at: datetime,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply a successful scrape result to the state dict (in place).

    Window-update semantics depend on the result source:

    - "scrape" (full tmux /status capture): REPLACE the windows dict — the
      capture is authoritative and stale keys must not linger.
    - "jsonl" (codex rollout files): MERGE per key. The rollout files only
      carry the base 5h/week windows, never the Spark sublimits
      (5h-gpt-5-3-codex-spark / week-...), which come from the scrape alone.
      Merging carries the last scraped Spark values forward so the plasmoid
      keeps showing them.

    ``events=None`` leaves last_events untouched; a list (even empty)
    overwrites it.
    """
    providers_state = state.setdefault("providers", {})
    provider_state = providers_state.setdefault(provider, {})
    accounts_state = provider_state.setdefault("accounts", {})
    account_state = accounts_state.setdefault(account, {})

    source = getattr(result, "source", "scrape")
    windows_state: dict[str, Any] = (
        dict(account_state.get("windows") or {}) if source == "jsonl" else {}
    )
    for w in result.windows:
        windows_state[w.key] = {
            "label": w.label,
            "percent_used": w.percent_used,
            "resets_at": w.resets_at.isoformat() if w.resets_at else None,
        }

    account_state["windows"] = windows_state
    account_state["last_scrape"] = captured_at.isoformat()
    account_state["source"] = source
    fetched_at = getattr(result, "fetched_at", None) or captured_at
    account_state["fetched_at"] = fetched_at.isoformat()

    if events is not None:
        account_state["last_events"] = [
            {
                "event_type": e["event_type"],
                "window_key": e["window_key"],
                "occurred_at": e["occurred_at"],
            }
            for e in events
        ]

    state["updated_at"] = captured_at.isoformat()
    return state


class Storage:
    """Persistent storage backed by SQLite and an atomic JSON state file."""

    def __init__(self, db_path: Path, state_json_path: Path) -> None:
        self._db_path = db_path
        self._state_json_path = state_json_path

        # Ensure parent directories exist.
        db_path.parent.mkdir(parents=True, exist_ok=True)
        state_json_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._ensure_tables()
        log.debug("Storage initialised: db=%s state=%s", db_path, state_json_path)

    # ------------------------------------------------------------------
    # Schema bootstrap
    # ------------------------------------------------------------------

    def _ensure_tables(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(_SCHEMA_SQL)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Scrapes
    # ------------------------------------------------------------------

    def record_scrape(
        self,
        provider: str,
        account: str,
        windows: list[QuotaWindow],
        captured_at: datetime,
    ) -> None:
        """Insert one row per QuotaWindow into the scrapes table."""
        rows = [
            (
                provider,
                account,
                w.key,
                w.label,
                w.percent_used,
                _iso(w.resets_at) if w.resets_at else None,
                _iso(captured_at),
                w.raw_text,
            )
            for w in windows
        ]
        self._conn.executemany(
            "INSERT INTO scrapes "
            "(provider, account, window_key, label, percent_used, resets_at, captured_at, raw_text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()
        log.debug(
            "Recorded %d scrape rows for %s/%s at %s",
            len(rows),
            provider,
            account,
            _iso(captured_at),
        )

    # ------------------------------------------------------------------
    # Scrape attempts
    # ------------------------------------------------------------------

    def record_attempt(
        self,
        provider: str,
        account: str,
        started_at: datetime,
        duration_ms: int,
        success: bool,
        error: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO scrape_attempts "
            "(provider, account, started_at, duration_ms, success, error) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (provider, account, _iso(started_at), duration_ms, int(success), error),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def record_event(self, event: dict[str, Any]) -> None:
        """Insert a row into the events table from a dict."""
        self._conn.execute(
            "INSERT INTO events "
            "(provider, account, window_key, event_type, occurred_at, "
            "detected_between_start, detected_between_end, "
            "peak_percent, end_percent, threshold, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event["provider"],
                event["account"],
                event["window_key"],
                event["event_type"],
                event["occurred_at"],
                event.get("detected_between_start"),
                event.get("detected_between_end"),
                event.get("peak_percent"),
                event.get("end_percent"),
                event.get("threshold"),
                json.dumps(event["metadata"]) if event.get("metadata") else None,
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_last_successful_scrape(
        self, provider: str, account: str, window_key: str
    ) -> dict[str, Any] | None:
        """Return the most recent scrape row for the given window, or None."""
        row = self._conn.execute(
            "SELECT * FROM scrapes "
            "WHERE provider = ? AND account = ? AND window_key = ? "
            "ORDER BY captured_at DESC LIMIT 1",
            (provider, account, window_key),
        ).fetchone()
        return dict(row) if row else None

    def get_last_scrape_time(
        self, provider: str, account: str
    ) -> datetime | None:
        """Return the timestamp of the most recent scrape attempt (for min-interval enforcement)."""
        row = self._conn.execute(
            "SELECT started_at FROM scrape_attempts "
            "WHERE provider = ? AND account = ? "
            "ORDER BY started_at DESC LIMIT 1",
            (provider, account),
        ).fetchone()
        return _parse_iso(row["started_at"]) if row else None

    def get_launch_count_24h(self, provider: str, account: str) -> int:
        """Count scrape_attempts in the last 24 hours."""
        cutoff = _iso(datetime.now(timezone.utc) - timedelta(hours=24))
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM scrape_attempts "
            "WHERE provider = ? AND account = ? AND started_at >= ?",
            (provider, account, cutoff),
        ).fetchone()
        return int(row["cnt"])

    def get_consecutive_failures(self, provider: str, account: str) -> int:
        """Count consecutive failed attempts at the tail of scrape_attempts."""
        rows = self._conn.execute(
            "SELECT success FROM scrape_attempts "
            "WHERE provider = ? AND account = ? "
            "ORDER BY started_at DESC",
            (provider, account),
        ).fetchall()
        count = 0
        for r in rows:
            if r["success"]:
                break
            count += 1
        return count

    def get_scrapes_since(
        self,
        provider: str,
        account: str,
        window_key: str,
        since: datetime,
    ) -> list[dict[str, Any]]:
        """Return scrape rows since *since* for reporting."""
        rows = self._conn.execute(
            "SELECT * FROM scrapes "
            "WHERE provider = ? AND account = ? AND window_key = ? AND captured_at >= ? "
            "ORDER BY captured_at ASC",
            (provider, account, window_key, _iso(since)),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_events(
        self,
        provider: str | None = None,
        account: str | None = None,
        window_key: str | None = None,
        event_type: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Filterable query on the events table."""
        clauses: list[str] = []
        params: list[Any] = []
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider)
        if account is not None:
            clauses.append("account = ?")
            params.append(account)
        if window_key is not None:
            clauses.append("window_key = ?")
            params.append(window_key)
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if since is not None:
            clauses.append("occurred_at >= ?")
            params.append(_iso(since))
        if until is not None:
            clauses.append("occurred_at <= ?")
            params.append(_iso(until))

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM events{where} ORDER BY occurred_at DESC",  # noqa: S608
            params,
        ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if d.get("metadata"):
                d["metadata"] = json.loads(d["metadata"])
            results.append(d)
        return results

    def get_peak_since_last_reset(
        self, provider: str, account: str, window_key: str
    ) -> int:
        """Return the max percent_used since the last reset event (or all time if none)."""
        last_reset = self._conn.execute(
            "SELECT occurred_at FROM events "
            "WHERE provider = ? AND account = ? AND window_key = ? AND event_type = 'reset' "
            "ORDER BY occurred_at DESC LIMIT 1",
            (provider, account, window_key),
        ).fetchone()

        if last_reset:
            row = self._conn.execute(
                "SELECT MAX(percent_used) AS peak FROM scrapes "
                "WHERE provider = ? AND account = ? AND window_key = ? AND captured_at >= ?",
                (provider, account, window_key, last_reset["occurred_at"]),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT MAX(percent_used) AS peak FROM scrapes "
                "WHERE provider = ? AND account = ? AND window_key = ?",
                (provider, account, window_key),
            ).fetchone()

        return int(row["peak"]) if row and row["peak"] is not None else 0

    # ------------------------------------------------------------------
    # Atomic state JSON
    # ------------------------------------------------------------------

    def write_state_json(self, state: dict[str, Any]) -> None:
        """Crash-safe write: write to .tmp, fsync, then atomic rename."""
        tmp_path = self._state_json_path.with_suffix(".json.tmp")
        data = json.dumps(state, indent=2, sort_keys=True)
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.write(fd, data.encode())
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(str(tmp_path), str(self._state_json_path))
        log.debug("Wrote state JSON to %s", self._state_json_path)

    def read_state_json(self) -> dict[str, Any] | None:
        """Read current state.json. Returns None if the file does not exist."""
        if not self._state_json_path.exists():
            return None
        try:
            with open(self._state_json_path) as f:
                return json.load(f)  # type: ignore[no-any-return]
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Failed to read state JSON: %s", exc)
            return None
