"""Source-health tracking for API-first providers (claude, codex).

Providers with an API primary source try it first on every cycle. After
``API_FAILURE_THRESHOLD`` *consecutive* API failures the source is considered
degraded and the provider falls straight through to its fallback chain
(JSONL / tmux scrape) without paying the API attempt each time. While
degraded, the API is re-probed at most once every ``API_REPROBE_INTERVAL_SEC``
so it can recover automatically.

Failure taxonomy:

* :class:`SourceUnavailable` -- the source cannot even be attempted right now
  (missing binary, missing credentials file, expired token). Deterministic
  local condition; does NOT count toward the degraded threshold because
  retrying costs nothing and the condition heals externally (e.g. a running
  Claude Code session refreshes the OAuth token).
* :class:`SourceError` -- an actual attempt failed (HTTP != 200 incl. 429,
  JSON-RPC error, timeout, missing required fields). Counts toward degraded.

Health state is persisted in a small JSON file next to state.json so the
daemon scheduler and the ``refresh`` CLI share one consistent view. Error
strings stored/logged here must never contain tokens or header values.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_quota.config import DEFAULT_STATE_DIR

log = logging.getLogger(__name__)

API_FAILURE_THRESHOLD = 3
API_REPROBE_INTERVAL_SEC = 30 * 60

DEFAULT_HEALTH_PATH = DEFAULT_STATE_DIR / "source_health.json"


class SourceUnavailable(Exception):
    """Primary source cannot be attempted (no failure-count impact)."""


class SourceError(Exception):
    """Primary source attempt failed (counts toward degraded threshold)."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SourceHealth:
    """Persistent per-(provider, account) API failure counters.

    The JSON file is re-read on every operation (no in-memory caching): the
    scheduler re-instantiates providers per scrape and the CLI runs in a
    separate process, so the file is the single source of truth.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or DEFAULT_HEALTH_PATH

    # ------------------------------------------------------------------
    # File I/O
    # ------------------------------------------------------------------

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            with open(self._path) as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("source-health: failed to read %s: %s", self._path, exc)
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        """Atomic write (tmp + rename) so a crash never leaves partial JSON."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
            os.rename(tmp, self._path)
        except OSError as exc:
            log.warning("source-health: failed to write %s: %s", self._path, exc)

    @staticmethod
    def _key(provider: str, account: str) -> str:
        return f"{provider}/{account}"

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def api_failures(self, provider: str, account: str) -> int:
        entry = self._load().get(self._key(provider, account), {})
        return int(entry.get("api_failures", 0))

    def is_degraded(self, provider: str, account: str) -> bool:
        return self.api_failures(provider, account) >= API_FAILURE_THRESHOLD

    def should_try_api(
        self, provider: str, account: str, now: datetime | None = None
    ) -> bool:
        """True if the API should be attempted this cycle.

        Healthy (< threshold consecutive failures): always try.
        Degraded: only re-probe once every API_REPROBE_INTERVAL_SEC.
        """
        entry = self._load().get(self._key(provider, account), {})
        failures = int(entry.get("api_failures", 0))
        if failures < API_FAILURE_THRESHOLD:
            return True
        last_attempt_raw = entry.get("last_api_attempt")
        if not last_attempt_raw:
            return True
        try:
            last_attempt = datetime.fromisoformat(last_attempt_raw)
        except ValueError:
            return True
        now = now or _utcnow()
        return (now - last_attempt).total_seconds() >= API_REPROBE_INTERVAL_SEC

    # ------------------------------------------------------------------
    # Updates
    # ------------------------------------------------------------------

    def record_api_success(
        self, provider: str, account: str, now: datetime | None = None
    ) -> None:
        now = now or _utcnow()
        data = self._load()
        entry = data.setdefault(self._key(provider, account), {})
        if int(entry.get("api_failures", 0)) >= API_FAILURE_THRESHOLD:
            log.info("source-health: %s/%s API recovered", provider, account)
        entry["api_failures"] = 0
        entry["last_api_attempt"] = now.isoformat()
        entry["last_api_success"] = now.isoformat()
        self._save(data)

    def record_api_failure(
        self, provider: str, account: str, now: datetime | None = None
    ) -> None:
        now = now or _utcnow()
        data = self._load()
        entry = data.setdefault(self._key(provider, account), {})
        entry["api_failures"] = int(entry.get("api_failures", 0)) + 1
        entry["last_api_attempt"] = now.isoformat()
        self._save(data)
        if entry["api_failures"] == API_FAILURE_THRESHOLD:
            log.warning(
                "source-health: %s/%s API degraded after %d consecutive failures — "
                "falling back to scrape chain (re-probe every %ds)",
                provider,
                account,
                entry["api_failures"],
                API_REPROBE_INTERVAL_SEC,
            )
