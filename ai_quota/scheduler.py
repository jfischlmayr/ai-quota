"""Internal scheduler with jitter, single-flight, and cap enforcement."""

from __future__ import annotations

import logging
import random
import threading
from datetime import datetime, timezone
from typing import Any

from ai_quota.alerts import AlertManager
from ai_quota.config import (
    BACKOFF_INTERVAL_MIN,
    DAILY_LAUNCH_CAP,
    DEFAULT_SCRAPE_TIMEOUT,
    JITTER_RANGE_SEC,
    MIN_SCRAPE_INTERVAL_SEC,
    AccountConfig,
    Config,
    ProviderConfig,
)
from ai_quota.events import detect_events
from ai_quota.locks import LockHeld, ProviderLock
from ai_quota.providers.base import Account, ScrapeErr, ScrapeOk
from ai_quota.sources import SourceHealth
from ai_quota.storage import Storage

log = logging.getLogger(__name__)

# Providers whose primary data source is an API (cheap, no TUI launch).
# While their API is healthy they may poll faster than the configured
# tmux-scrape cadence:
#   - claude: OAuth usage endpoint; upstream floor is 180 s, our effective
#     floor is max(MIN_SCRAPE_INTERVAL_SEC=240 s, 5 min) — comfortably above.
#   - codex: app-server spawn is heavier than an HTTP GET but still cheap;
#     5 min is fine.
# Once a provider's API is degraded (see ai_quota.sources) it falls back to
# the configured interval_minutes (15 min scrape cadence).
API_SOURCE_PROVIDERS = frozenset({"claude", "codex"})
API_POLL_INTERVAL_MINUTES = 5

# Provider name -> module attribute path for lazy instantiation.
_PROVIDER_CLASSES: dict[str, tuple[str, str]] = {
    "claude": ("ai_quota.providers.claude", "ClaudeProvider"),
    "codex": ("ai_quota.providers.codex", "CodexProvider"),
    "gemini": ("ai_quota.providers.gemini", "GeminiProvider"),
    "antigravity": ("ai_quota.providers.antigravity", "AntigravityProvider"),
}


def _make_provider(name: str, accounts_config: list[AccountConfig]) -> Any:
    """Instantiate a provider by name.  Returns the provider object or None."""
    entry = _PROVIDER_CLASSES.get(name)
    if entry is None:
        log.warning("Unknown provider %r — skipping", name)
        return None
    module_path, class_name = entry
    try:
        import importlib

        mod = importlib.import_module(module_path)
        cls = getattr(mod, class_name)
        return cls(accounts_config)
    except Exception:  # noqa: BLE001
        log.exception("Failed to load provider %r from %s", name, module_path)
        return None


class Scheduler:
    """Periodically scrapes each configured provider, respecting jitter and caps."""

    def __init__(self, config: Config, storage: Storage) -> None:
        self._config = config
        self._storage = storage
        self._alerts = AlertManager(config.alerts)
        self._stop_event = threading.Event()
        self._source_health = SourceHealth(config.state_dir / "source_health.json")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Main loop.  Runs forever, scheduling scrapes per config."""
        log.info("Scheduler starting — %d provider(s) configured", len(self._config.providers))

        while not self._stop_event.is_set():
            for provider_name, provider_config in self._config.providers.items():
                if self._stop_event.is_set():
                    break
                if not provider_config.enabled:
                    continue

                provider = _make_provider(provider_name, provider_config.accounts)
                if provider is None:
                    continue

                for account_config in provider_config.accounts:
                    if self._stop_event.is_set():
                        break
                    if not self._should_scrape(
                        provider_name, account_config.name, provider_config
                    ):
                        continue
                    self._run_scrape(provider_name, account_config)

            # Sleep until next cycle (with jitter), checking stop flag periodically.
            if self._stop_event.is_set():
                break

            # Pick the shortest effective interval across providers for the
            # main loop sleep, then add jitter. API-healthy providers poll at
            # API_POLL_INTERVAL_MINUTES; everyone else (and degraded APIs)
            # keeps the configured scrape cadence. Per-provider gating happens
            # in _should_scrape, so a short sleep never over-polls the others.
            min_interval = min(
                (
                    self._effective_interval_minutes(name, pc)
                    for name, pc in self._config.providers.items()
                    if pc.enabled
                ),
                default=5,
            )
            delay = self._next_scrape_delay_sec(min_interval)
            log.debug("Scheduler sleeping %.1fs until next cycle", delay)
            self._stop_event.wait(timeout=delay)

        log.info("Scheduler stopped")

    def stop(self) -> None:
        """Signal the scheduler to stop."""
        log.info("Scheduler stop requested")
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Gating logic
    # ------------------------------------------------------------------

    def _api_healthy(self, provider: str, account: str) -> bool:
        """True if this provider polls a healthy API primary source."""
        return provider in API_SOURCE_PROVIDERS and not self._source_health.is_degraded(
            provider, account
        )

    def _effective_interval_minutes(
        self, provider: str, provider_config: ProviderConfig
    ) -> int:
        """Poll interval for a provider: faster while its API source is healthy."""
        if provider in API_SOURCE_PROVIDERS:
            for account in provider_config.accounts:
                if not self._source_health.is_degraded(provider, account.name):
                    return min(API_POLL_INTERVAL_MINUTES, provider_config.interval_minutes)
        return provider_config.interval_minutes

    def _should_scrape(
        self, provider: str, account: str, provider_config: ProviderConfig
    ) -> bool:
        """Check effective interval, daily cap, and failure backoff."""
        api_healthy = self._api_healthy(provider, account)

        # 1. Interval gate: hard floor MIN_SCRAPE_INTERVAL_SEC, plus the
        #    provider's effective interval (with 20% slack so jitter in the
        #    cycle sleep does not skip a whole cycle).
        last_time = self._storage.get_last_scrape_time(provider, account)
        if last_time is not None:
            elapsed = (datetime.now(timezone.utc) - last_time).total_seconds()
            effective_sec = self._effective_interval_minutes(provider, provider_config) * 60
            gate_sec = max(float(MIN_SCRAPE_INTERVAL_SEC), effective_sec * 0.8)
            if elapsed < gate_sec:
                log.debug(
                    "Skipping %s/%s — last scrape %.0fs ago (gate %.0fs)",
                    provider,
                    account,
                    elapsed,
                    gate_sec,
                )
                return False

        # 2. Daily cap: if >= DAILY_LAUNCH_CAP, switch to 30-min interval.
        #    The cap exists to bound expensive TUI launches; a provider on a
        #    healthy API source is exempt (its polls are cheap HTTP/RPC calls
        #    and 5-min polling alone would exceed the cap within a day).
        count_24h = self._storage.get_launch_count_24h(provider, account)
        if count_24h >= DAILY_LAUNCH_CAP and not api_healthy:
            if last_time is not None:
                elapsed_since = (datetime.now(timezone.utc) - last_time).total_seconds()
                if elapsed_since < BACKOFF_INTERVAL_MIN * 60:
                    log.info(
                        "Skipping %s/%s — daily cap reached (%d/%d), backoff %.0fs remaining",
                        provider,
                        account,
                        count_24h,
                        DAILY_LAUNCH_CAP,
                        BACKOFF_INTERVAL_MIN * 60 - elapsed_since,
                    )
                    return False

        # 3. Consecutive failures: if >= 3, use 30-min backoff.
        consecutive_failures = self._storage.get_consecutive_failures(provider, account)
        if consecutive_failures >= 3:
            if last_time is not None:
                elapsed_since = (datetime.now(timezone.utc) - last_time).total_seconds()
                if elapsed_since < BACKOFF_INTERVAL_MIN * 60:
                    log.info(
                        "Skipping %s/%s — %d consecutive failures, backoff %.0fs remaining",
                        provider,
                        account,
                        consecutive_failures,
                        BACKOFF_INTERVAL_MIN * 60 - elapsed_since,
                    )
                    return False

        return True

    def _next_scrape_delay(self, provider_config: ProviderConfig) -> float:
        """Interval + random jitter +/-60s (but never below MIN_SCRAPE_INTERVAL_SEC)."""
        return self._next_scrape_delay_sec(provider_config.interval_minutes)

    def _next_scrape_delay_sec(self, interval_minutes: int) -> float:
        """Compute delay in seconds from an interval in minutes, plus jitter."""
        base = interval_minutes * 60.0
        jitter = random.uniform(-JITTER_RANGE_SEC, JITTER_RANGE_SEC)
        delay = base + jitter
        return max(delay, float(MIN_SCRAPE_INTERVAL_SEC))

    # ------------------------------------------------------------------
    # Scrape execution
    # ------------------------------------------------------------------

    def _run_scrape(self, provider_name: str, account_config: AccountConfig) -> None:
        """Execute a single scrape with locking, timeout, event detection, state update."""
        account = Account(
            name=account_config.name,
            env=account_config.env,
            extra=account_config.extra,
        )
        started_at = datetime.now(timezone.utc)

        # Acquire provider lock (non-blocking).
        try:
            with ProviderLock(provider_name, self._config.lock_dir):
                self._execute_scrape(provider_name, account_config, account, started_at)
        except LockHeld:
            log.info(
                "Skipping %s/%s — lock already held by another process",
                provider_name,
                account.name,
            )

    def _execute_scrape(
        self,
        provider_name: str,
        account_config: AccountConfig,
        account: Account,
        started_at: datetime,
    ) -> None:
        """Inner scrape logic — called while holding the provider lock."""
        provider = _make_provider(provider_name, [account_config])
        if provider is None:
            return

        result: ScrapeOk | ScrapeErr | None = None
        error_msg: str | None = None
        timed_out = threading.Event()

        def _do_scrape() -> None:
            nonlocal result
            try:
                result = provider.scrape(account, timeout=DEFAULT_SCRAPE_TIMEOUT)
            except Exception as exc:  # noqa: BLE001
                nonlocal error_msg
                error_msg = str(exc)
                log.exception("Unhandled error scraping %s/%s", provider_name, account.name)

        # Run scrape in a thread with a timeout.
        scrape_thread = threading.Thread(target=_do_scrape, daemon=True)
        scrape_thread.start()
        scrape_thread.join(timeout=DEFAULT_SCRAPE_TIMEOUT)

        finished_at = datetime.now(timezone.utc)
        duration_ms = int((finished_at - started_at).total_seconds() * 1000)

        if scrape_thread.is_alive():
            timed_out.set()
            log.error(
                "Scrape timed out after %ds for %s/%s",
                DEFAULT_SCRAPE_TIMEOUT,
                provider_name,
                account.name,
            )
            self._storage.record_attempt(
                provider=provider_name,
                account=account.name,
                started_at=started_at,
                duration_ms=duration_ms,
                success=False,
                error=f"timeout after {DEFAULT_SCRAPE_TIMEOUT}s",
            )
            return

        if error_msg is not None or result is None:
            self._storage.record_attempt(
                provider=provider_name,
                account=account.name,
                started_at=started_at,
                duration_ms=duration_ms,
                success=False,
                error=error_msg or "no result",
            )
            return

        if isinstance(result, ScrapeErr):
            log.warning(
                "Scrape failed for %s/%s: %s",
                provider_name,
                account.name,
                result.reason,
            )
            self._storage.record_attempt(
                provider=provider_name,
                account=account.name,
                started_at=started_at,
                duration_ms=duration_ms,
                success=False,
                error=result.reason,
            )
            return

        # Success path.
        assert isinstance(result, ScrapeOk)
        captured_at = datetime.now(timezone.utc)

        log.info(
            "Scrape succeeded for %s/%s — %d windows in %dms via %s",
            provider_name,
            account.name,
            len(result.windows),
            duration_ms,
            getattr(result, "source", "scrape"),
        )

        # 1. Record the attempt.
        self._storage.record_attempt(
            provider=provider_name,
            account=account.name,
            started_at=started_at,
            duration_ms=duration_ms,
            success=True,
        )

        # 2. Record scrape data.
        self._storage.record_scrape(
            provider=provider_name,
            account=account.name,
            windows=result.windows,
            captured_at=captured_at,
        )

        # 3. Detect events.
        provider_config = self._config.providers.get(provider_name)
        interval_sec = (provider_config.interval_minutes * 60) if provider_config else 300

        events = detect_events(
            storage=self._storage,
            provider=provider_name,
            account=account.name,
            windows=result.windows,
            captured_at=captured_at,
            notify_at_percent=self._config.alerts.notify_at_percent,
            underused_threshold=self._config.analysis.underused_threshold,
            configured_interval_sec=interval_sec,
        )

        for event in events:
            self._storage.record_event(event)

        # 3b. Fire user notifications for the detected events (no-op if alerts disabled).
        self._alerts.fire_for_events(events)

        # 4. Update state.json.
        self._update_state_json(provider_name, account.name, result, captured_at, events)

    def _update_state_json(
        self,
        provider_name: str,
        account_name: str,
        result: ScrapeOk,
        captured_at: datetime,
        events: list[dict[str, Any]],
    ) -> None:
        """Merge new scrape data into the atomic state.json."""
        state = self._storage.read_state_json() or {}

        providers_state = state.setdefault("providers", {})
        provider_state = providers_state.setdefault(provider_name, {})
        accounts_state = provider_state.setdefault("accounts", {})
        account_state = accounts_state.setdefault(account_name, {})

        windows_state: dict[str, Any] = {}
        for w in result.windows:
            windows_state[w.key] = {
                "label": w.label,
                "percent_used": w.percent_used,
                "resets_at": w.resets_at.isoformat() if w.resets_at else None,
            }

        account_state["windows"] = windows_state
        account_state["last_scrape"] = captured_at.isoformat()
        # Additive fields (2026-07-05): which source-chain link produced the
        # data and when it was actually fetched. Existing consumers (plasmoid,
        # web view, KPI dash, panel formatters, handoff hint) ignore unknown
        # keys, so this is backward compatible.
        account_state["source"] = getattr(result, "source", "scrape")
        account_state["fetched_at"] = captured_at.isoformat()

        if events:
            account_state["last_events"] = [
                {
                    "event_type": e["event_type"],
                    "window_key": e["window_key"],
                    "occurred_at": e["occurred_at"],
                }
                for e in events
            ]

        state["updated_at"] = captured_at.isoformat()
        self._storage.write_state_json(state)
