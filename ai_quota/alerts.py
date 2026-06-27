"""Notification system that fires on events."""
from __future__ import annotations

import logging
import subprocess
from typing import Any

from ai_quota.config import AlertsConfig

log = logging.getLogger(__name__)


class AlertManager:
    """Processes detected events and fires user-configured notifications."""

    def __init__(self, config: AlertsConfig) -> None:
        self._config = config

    def fire_for_events(self, events: list[dict[str, Any]]) -> None:
        """Process events and fire notifications as configured."""
        if not self._config.enabled:
            return

        for event in events:
            event_type: str = event.get("event_type", "")
            provider: str = event.get("provider", "unknown")
            account: str = event.get("account", "unknown")
            window_key: str = event.get("window_key", "unknown")

            if event_type == "threshold_crossed":
                threshold: int | None = event.get("threshold")
                if threshold is not None and threshold in self._config.notify_at_percent:
                    self._fire(
                        title=f"{provider}/{account} quota warning",
                        body=f"{window_key} crossed {threshold}% usage threshold",
                    )

            elif event_type == "limit_hit":
                if self._config.notify_on_limit_hit:
                    end_pct = event.get("end_percent", 100)
                    self._fire(
                        title=f"{provider}/{account} limit reached",
                        body=f"{window_key} has hit its usage limit ({end_pct}%)",
                    )

            elif event_type == "reset":
                if self._config.notify_on_reset:
                    peak = event.get("peak_percent", 0)
                    self._fire(
                        title=f"{provider}/{account} quota reset",
                        body=f"{window_key} has been reset (peak was {peak}%)",
                    )

            elif event_type == "underused_window":
                if self._config.notify_on_underused_reset:
                    peak = event.get("peak_percent", 0)
                    self._fire(
                        title=f"{provider}/{account} underused window",
                        body=(
                            f"{window_key} was reset with only {peak}% peak usage — "
                            f"consider using more of your quota"
                        ),
                    )

            else:
                log.debug("Ignoring unknown event type %r", event_type)

    def _fire(self, title: str, body: str) -> None:
        """Execute the notify_command with substituted title/body."""
        if not self._config.notify_command:
            log.debug("No notify_command configured — skipping notification")
            return

        try:
            cmd = self._config.notify_command.format_map({"title": title, "body": body})
        except (KeyError, ValueError) as exc:
            log.error(
                "Failed to format notify_command %r with title=%r body=%r: %s",
                self._config.notify_command,
                title,
                body,
                exc,
            )
            return

        log.info("Firing notification: %s", cmd)
        try:
            subprocess.run(
                cmd,
                shell=True,  # noqa: S602 — intentionally user-configured
                timeout=30,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            log.error("Notification command timed out after 30s: %s", cmd)
        except Exception:  # noqa: BLE001
            log.exception("Notification command failed: %s", cmd)
