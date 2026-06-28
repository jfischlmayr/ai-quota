"""AlertManager: the enabled-gate and event→notification mapping."""

from __future__ import annotations

from unittest.mock import patch

from ai_quota.alerts import AlertManager
from ai_quota.config import AlertsConfig


def _cfg(**kw) -> AlertsConfig:
    base = dict(
        enabled=True,
        notify_command="notify-send {title} {body}",
        notify_at_percent=[90, 97],
        notify_on_limit_hit=True,
        notify_on_reset=False,
    )
    base.update(kw)
    return AlertsConfig(**base)


def _threshold_event(threshold: int) -> dict:
    return {
        "event_type": "threshold_crossed",
        "provider": "claude",
        "account": "personal",
        "window_key": "week",
        "threshold": threshold,
    }


def test_disabled_fires_nothing():
    with patch("ai_quota.alerts.subprocess.run") as run:
        AlertManager(_cfg(enabled=False)).fire_for_events([_threshold_event(97)])
    run.assert_not_called()


def test_threshold_in_list_fires():
    with patch("ai_quota.alerts.subprocess.run") as run:
        AlertManager(_cfg()).fire_for_events([_threshold_event(97)])
    run.assert_called_once()
    cmd = run.call_args.args[0]
    assert "claude/personal" in cmd and "week" in cmd and "97%" in cmd


def test_threshold_not_in_list_is_ignored():
    with patch("ai_quota.alerts.subprocess.run") as run:
        AlertManager(_cfg()).fire_for_events([_threshold_event(50)])  # 50 not in [90,97]
    run.assert_not_called()


def test_limit_hit_fires_when_enabled():
    event = {
        "event_type": "limit_hit",
        "provider": "antigravity",
        "account": "default",
        "window_key": "claude-gpt-weekly",
        "end_percent": 100,
    }
    with patch("ai_quota.alerts.subprocess.run") as run:
        AlertManager(_cfg()).fire_for_events([event])
    run.assert_called_once()
    assert "limit reached" in run.call_args.args[0]
