"""Tests for the API primary sources (claude OAuth usage, codex app-server),
the codex session-JSONL fallback, and the SourceHealth degraded logic."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_quota.providers.base import ScrapeOk
from ai_quota.providers.claude import parse_api_usage
from ai_quota.providers.codex import (
    _latest_rollout_rate_limits,
    parse_app_server_rate_limits,
    parse_session_rate_limits,
)
from ai_quota.sources import (
    API_FAILURE_THRESHOLD,
    API_REPROBE_INTERVAL_SEC,
    SourceError,
    SourceHealth,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _local_naive(iso: str) -> datetime:
    return datetime.fromisoformat(iso).astimezone().replace(tzinfo=None, microsecond=0)


# ── ScrapeOk back-compat ────────────────────────────────────────────


def test_scrape_ok_default_source_is_scrape() -> None:
    assert ScrapeOk(windows=[]).source == "scrape"


# ── Claude OAuth usage API ──────────────────────────────────────────


@pytest.fixture()
def claude_api_data() -> dict:
    return json.loads((FIXTURES / "claude_oauth_usage.json").read_text())


def test_claude_api_parse_keys(claude_api_data: dict) -> None:
    windows = parse_api_usage(claude_api_data)
    assert {w.key for w in windows} == {"session", "week"}


def test_claude_api_parse_percents(claude_api_data: dict) -> None:
    by_key = {w.key: w for w in parse_api_usage(claude_api_data)}
    assert by_key["session"].percent_used == 30
    assert by_key["week"].percent_used == 73


def test_claude_api_labels_match_scrape_path(claude_api_data: dict) -> None:
    """Labels must be identical to the tmux-scrape output so all state.json
    consumers keep rendering unchanged."""
    by_key = {w.key: w for w in parse_api_usage(claude_api_data)}
    assert by_key["session"].label == "Current session"
    assert by_key["week"].label == "Current week (all models)"


def test_claude_api_resets_converted_to_local_naive(claude_api_data: dict) -> None:
    by_key = {w.key: w for w in parse_api_usage(claude_api_data)}
    assert by_key["week"].resets_at == _local_naive("2026-07-08T14:00:00.095953+00:00")
    assert by_key["week"].resets_at.tzinfo is None


def test_claude_api_utilization_rounding() -> None:
    data = {"five_hour": {"utilization": 72.6, "resets_at": None}}
    windows = parse_api_usage(data)
    assert windows[0].percent_used == 73


def test_claude_api_missing_five_hour_raises() -> None:
    with pytest.raises(SourceError):
        parse_api_usage({"seven_day": {"utilization": 10.0}})
    with pytest.raises(SourceError):
        parse_api_usage({"five_hour": {"utilization": None}})


def test_claude_api_scoped_limits_dropped(claude_api_data: dict) -> None:
    """The weekly_scoped per-model limit (Fable, 55%) must not appear —
    parity with the scrape parser's per-model-week guard."""
    percents = [w.percent_used for w in parse_api_usage(claude_api_data)]
    assert 55 not in percents


# ── Codex app-server API ────────────────────────────────────────────


@pytest.fixture()
def codex_api_result() -> dict:
    return json.loads((FIXTURES / "codex_app_server_rate_limits.json").read_text())


def test_codex_api_parse_keys(codex_api_result: dict) -> None:
    windows = parse_app_server_rate_limits(codex_api_result)
    assert {w.key for w in windows} == {
        "5h",
        "week",
        "5h-gpt-5-3-codex-spark",
        "week-gpt-5-3-codex-spark",
    }


def test_codex_api_parse_percents(codex_api_result: dict) -> None:
    by_key = {w.key: w for w in parse_app_server_rate_limits(codex_api_result)}
    assert by_key["5h"].percent_used == 30
    assert by_key["week"].percent_used == 81
    assert by_key["5h-gpt-5-3-codex-spark"].percent_used == 0
    assert by_key["week-gpt-5-3-codex-spark"].percent_used == 5


def test_codex_api_resets_from_unix(codex_api_result: dict) -> None:
    by_key = {w.key: w for w in parse_app_server_rate_limits(codex_api_result)}
    assert by_key["5h"].resets_at == datetime.fromtimestamp(1783220236)
    assert by_key["week"].resets_at == datetime.fromtimestamp(1783389426)


def test_codex_api_base_entry_not_duplicated(codex_api_result: dict) -> None:
    """rateLimitsByLimitId repeats the base 'codex' entry — it must map onto
    the plain 5h/week keys exactly once."""
    keys = [w.key for w in parse_app_server_rate_limits(codex_api_result)]
    assert keys.count("5h") == 1
    assert keys.count("week") == 1


def test_codex_api_missing_primary_raises() -> None:
    with pytest.raises(SourceError):
        parse_app_server_rate_limits({"rateLimits": {"secondary": {"usedPercent": 5}}})
    with pytest.raises(SourceError):
        parse_app_server_rate_limits({})


# ── Codex session-JSONL fallback ────────────────────────────────────


def _session_rl(percent_5h: float, percent_week: float, resets_5h: int, resets_week: int) -> dict:
    return {
        "limit_id": "codex",
        "limit_name": None,
        "primary": {"used_percent": percent_5h, "window_minutes": 300, "resets_at": resets_5h},
        "secondary": {"used_percent": percent_week, "window_minutes": 10080, "resets_at": resets_week},
    }


def test_codex_jsonl_parse_fresh_windows() -> None:
    now = datetime(2026, 7, 5, 1, 0, 0)
    future_5h = int((now + timedelta(hours=2)).timestamp())
    future_week = int((now + timedelta(days=2)).timestamp())
    windows = parse_session_rate_limits(
        _session_rl(25.0, 80.0, future_5h, future_week), now=now
    )
    by_key = {w.key: w for w in windows}
    assert by_key["5h"].percent_used == 25
    assert by_key["week"].percent_used == 80
    assert by_key["5h"].resets_at == datetime.fromtimestamp(future_5h)


def test_codex_jsonl_expired_window_treated_as_reset() -> None:
    """A resets_at in the past means the window reset after the session
    sample was written: report 0% (derived), drop the stale reset time."""
    now = datetime(2026, 7, 5, 12, 0, 0)
    past_5h = int((now - timedelta(hours=3)).timestamp())
    future_week = int((now + timedelta(days=1)).timestamp())
    windows = parse_session_rate_limits(
        _session_rl(90.0, 40.0, past_5h, future_week), now=now
    )
    by_key = {w.key: w for w in windows}
    assert by_key["5h"].percent_used == 0
    assert by_key["5h"].resets_at is None
    assert "derived-reset" in by_key["5h"].raw_text
    # The still-running weekly window is untouched.
    assert by_key["week"].percent_used == 40
    assert "derived-reset" not in by_key["week"].raw_text


def test_codex_jsonl_missing_primary_raises() -> None:
    with pytest.raises(SourceError):
        parse_session_rate_limits({"secondary": {"used_percent": 5}})


def test_codex_jsonl_latest_line_wins(tmp_path: Path) -> None:
    """_latest_rollout_rate_limits must pick the LAST rate_limits line of the
    newest rollout file (fixture has 20%/78% then 25%/80%)."""
    day_dir = tmp_path / "2026" / "07" / "05"
    day_dir.mkdir(parents=True)
    fixture = (FIXTURES / "codex_rollout_tail.jsonl").read_text()
    (day_dir / "rollout-2026-07-05T00-10-00-test.jsonl").write_text(fixture)

    rate_limits = _latest_rollout_rate_limits(tmp_path)
    assert rate_limits is not None
    assert rate_limits["primary"]["used_percent"] == 25.0
    assert rate_limits["secondary"]["used_percent"] == 80.0


def test_codex_jsonl_no_sessions_dir_returns_none(tmp_path: Path) -> None:
    assert _latest_rollout_rate_limits(tmp_path / "missing") is None


def test_codex_jsonl_skips_file_without_rate_limits(tmp_path: Path) -> None:
    """A newer rollout without any rate_limits line must not mask an older
    one that has one."""
    day_dir = tmp_path / "2026" / "07" / "05"
    day_dir.mkdir(parents=True)
    older = day_dir / "rollout-2026-07-05T00-10-00-old.jsonl"
    older.write_text((FIXTURES / "codex_rollout_tail.jsonl").read_text())
    newer = day_dir / "rollout-2026-07-05T09-00-00-new.jsonl"
    newer.write_text('{"timestamp":"2026-07-05T09:00:00.000Z","type":"session_meta","payload":{"type":"session_meta"}}\n')
    import os
    now_ts = older.stat().st_mtime
    os.utime(newer, (now_ts + 60, now_ts + 60))

    rate_limits = _latest_rollout_rate_limits(tmp_path)
    assert rate_limits is not None
    assert rate_limits["primary"]["used_percent"] == 25.0


# ── SourceHealth degraded logic ─────────────────────────────────────


@pytest.fixture()
def health(tmp_path: Path) -> SourceHealth:
    return SourceHealth(tmp_path / "source_health.json")


def test_health_fresh_tries_api(health: SourceHealth) -> None:
    assert health.should_try_api("claude", "personal") is True
    assert health.is_degraded("claude", "personal") is False


def test_health_degraded_after_threshold(health: SourceHealth) -> None:
    for _ in range(API_FAILURE_THRESHOLD - 1):
        health.record_api_failure("claude", "personal")
    assert health.is_degraded("claude", "personal") is False
    assert health.should_try_api("claude", "personal") is True

    health.record_api_failure("claude", "personal")
    assert health.is_degraded("claude", "personal") is True
    assert health.should_try_api("claude", "personal") is False


def test_health_reprobe_after_interval(health: SourceHealth) -> None:
    now = datetime.now(timezone.utc)
    for _ in range(API_FAILURE_THRESHOLD):
        health.record_api_failure("codex", "default", now=now)
    assert health.should_try_api("codex", "default", now=now) is False

    later = now + timedelta(seconds=API_REPROBE_INTERVAL_SEC + 1)
    assert health.should_try_api("codex", "default", now=later) is True


def test_health_success_resets_failures(health: SourceHealth) -> None:
    for _ in range(API_FAILURE_THRESHOLD):
        health.record_api_failure("codex", "default")
    health.record_api_success("codex", "default")
    assert health.is_degraded("codex", "default") is False
    assert health.api_failures("codex", "default") == 0
    assert health.should_try_api("codex", "default") is True


def test_health_accounts_tracked_independently(health: SourceHealth) -> None:
    for _ in range(API_FAILURE_THRESHOLD):
        health.record_api_failure("claude", "personal")
    assert health.is_degraded("claude", "personal") is True
    assert health.is_degraded("codex", "default") is False


def test_health_survives_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "source_health.json"
    path.write_text("{not json")
    health = SourceHealth(path)
    assert health.should_try_api("claude", "personal") is True
    health.record_api_failure("claude", "personal")
    assert health.api_failures("claude", "personal") == 1
