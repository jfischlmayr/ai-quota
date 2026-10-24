"""Tests for the codex rollout-JSONL primary source, the per-cycle source
decision (decide_source) and the state.json merge semantics."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_quota.config import AccountConfig
from ai_quota.providers.base import Account, QuotaWindow, ScrapeOk, ScrapeSkip
from ai_quota.providers.codex import (
    CodexProvider,
    decide_source,
    latest_rollout_rate_limits,
    parse_session_rate_limits,
)
from ai_quota.storage import apply_result_to_state

FIXTURES = Path(__file__).resolve().parent / "fixtures"

NOW = datetime(2026, 7, 5, 12, 0, 0, tzinfo=timezone.utc)


def _min(n: float) -> timedelta:
    return timedelta(minutes=n)


# ── ScrapeOk / ScrapeSkip contract ──────────────────────────────────


def test_scrape_ok_default_source_is_scrape() -> None:
    assert ScrapeOk(windows=[]).source == "scrape"
    assert ScrapeOk(windows=[]).fetched_at is None


# ── parse_session_rate_limits (rollout payload -> windows) ──────────


def _session_rl(
    percent_5h: float, percent_week: float, resets_5h: int, resets_week: int
) -> dict:
    return {
        "limit_id": "codex",
        "limit_name": None,
        "primary": {
            "used_percent": percent_5h,
            "window_minutes": 300,
            "resets_at": resets_5h,
        },
        "secondary": {
            "used_percent": percent_week,
            "window_minutes": 10080,
            "resets_at": resets_week,
        },
    }


def test_jsonl_parse_fresh_windows() -> None:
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
    # Aggregate windows are account-wide (all models) — labelled consistently
    # with the scrape path so a merged state never mixes label styles per key.
    assert by_key["5h"].label == "5h · all models"
    assert by_key["week"].label == "Weekly · all models"


def test_jsonl_expired_window_treated_as_reset() -> None:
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


def test_jsonl_missing_primary_raises() -> None:
    with pytest.raises(ValueError):
        parse_session_rate_limits({"secondary": {"used_percent": 5}})


# ── latest_rollout_rate_limits (file discovery) ─────────────────────


def test_jsonl_latest_line_wins(tmp_path: Path) -> None:
    """Must pick the LAST rate_limits line of the newest rollout file
    (fixture has 20%/78% then 25%/80%) and return the line timestamp."""
    day_dir = tmp_path / "2026" / "07" / "05"
    day_dir.mkdir(parents=True)
    fixture = (FIXTURES / "codex_rollout_tail.jsonl").read_text()
    (day_dir / "rollout-2026-07-05T00-10-00-test.jsonl").write_text(fixture)

    found = latest_rollout_rate_limits(tmp_path)
    assert found is not None
    rate_limits, ts = found
    assert rate_limits["primary"]["used_percent"] == 25.0
    assert rate_limits["secondary"]["used_percent"] == 80.0
    assert ts == datetime(2026, 7, 5, 0, 45, 40, 970000, tzinfo=timezone.utc)


def test_jsonl_no_sessions_dir_returns_none(tmp_path: Path) -> None:
    assert latest_rollout_rate_limits(tmp_path / "missing") is None


def test_jsonl_skips_file_without_rate_limits(tmp_path: Path) -> None:
    """A newer rollout without any rate_limits line must not mask an older
    one that has one."""
    day_dir = tmp_path / "2026" / "07" / "05"
    day_dir.mkdir(parents=True)
    older = day_dir / "rollout-2026-07-05T00-10-00-old.jsonl"
    older.write_text((FIXTURES / "codex_rollout_tail.jsonl").read_text())
    newer = day_dir / "rollout-2026-07-05T09-00-00-new.jsonl"
    newer.write_text(
        '{"timestamp":"2026-07-05T09:00:00.000Z","type":"session_meta",'
        '"payload":{"type":"session_meta"}}\n'
    )
    now_ts = older.stat().st_mtime
    os.utime(newer, (now_ts + 60, now_ts + 60))

    found = latest_rollout_rate_limits(tmp_path)
    assert found is not None
    assert found[0]["primary"]["used_percent"] == 25.0


def test_jsonl_skips_payload_without_used_percent(tmp_path: Path) -> None:
    day_dir = tmp_path / "2026" / "07" / "05"
    day_dir.mkdir(parents=True)
    (day_dir / "rollout-2026-07-05T00-10-00-x.jsonl").write_text(
        '{"timestamp":"2026-07-05T00:20:00.000Z","type":"event_msg",'
        '"payload":{"type":"token_count","rate_limits":{"primary":{}}}}\n'
    )
    assert latest_rollout_rate_limits(tmp_path) is None


# ── decide_source: rule 1 (fresh jsonl) ─────────────────────────────


def test_decide_rule1_fresh_jsonl_used_no_tmux() -> None:
    d = decide_source(
        now=NOW, jsonl_ts=NOW - _min(10), last_tmux_at=None, known_resets=[]
    )
    assert d.action == "jsonl"


def test_decide_rule1_boundary_exactly_14min_is_stale() -> None:
    d = decide_source(
        now=NOW, jsonl_ts=NOW - _min(14), last_tmux_at=None, known_resets=[]
    )
    assert d.action != "jsonl"
    d2 = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(14) + timedelta(seconds=1),
        last_tmux_at=None,
        known_resets=[],
    )
    assert d2.action == "jsonl"


def test_decide_rule1_wins_over_post_reset() -> None:
    """Operator rule order: fresh jsonl means NO tmux, even if a known reset
    passed after the jsonl sample (rule 5 derives 0% for display instead)."""
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(10),
        last_tmux_at=NOW - _min(300),
        known_resets=[NOW - _min(40)],
    )
    assert d.action == "jsonl"


# ── decide_source: rule 2 (post-reset scrape) ───────────────────────


def test_decide_rule2_post_reset_triggers_scrape() -> None:
    reset = NOW - _min(40)  # past, grace of 30 min elapsed
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(120),  # stale and older than the reset
        last_tmux_at=NOW - _min(50),  # recent enough that rule 3 would NOT fire
        known_resets=[reset],
    )
    assert d.action == "scrape"
    assert "post-reset" in d.reason


def test_decide_rule2_grace_not_elapsed_no_scrape() -> None:
    reset = NOW - _min(20)  # past, but < 30 min ago
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(120),
        last_tmux_at=NOW - _min(10),
        known_resets=[reset],
    )
    assert d.action == "skip"


def test_decide_rule2_boundary_exactly_grace() -> None:
    reset = NOW - _min(30)
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(120),
        last_tmux_at=NOW - _min(50),
        known_resets=[reset],
    )
    assert d.action == "scrape"


def test_decide_rule2_data_newer_than_reset_no_scrape() -> None:
    """A tmux scrape after the reset already captured the new values."""
    reset = NOW - _min(90)
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(240),
        last_tmux_at=NOW - _min(10),  # newer than the reset
        known_resets=[reset],
    )
    assert d.action == "skip"


def test_decide_rule2_jsonl_newer_than_reset_no_scrape() -> None:
    reset = NOW - _min(240)
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(90),  # stale (>14m) but newer than the reset
        last_tmux_at=NOW - _min(10),
        known_resets=[reset],
    )
    assert d.action == "skip"


def test_decide_rule2_future_reset_ignored() -> None:
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(90),
        last_tmux_at=NOW - _min(10),
        known_resets=[NOW + _min(60)],
    )
    assert d.action == "skip"


# ── decide_source: rule 3 (idle fallback) ───────────────────────────


def test_decide_rule3_no_data_at_all_scrapes() -> None:
    d = decide_source(now=NOW, jsonl_ts=None, last_tmux_at=None, known_resets=[])
    assert d.action == "scrape"
    assert "idle" in d.reason


def test_decide_rule3_stale_jsonl_and_old_tmux_scrapes() -> None:
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(120),
        last_tmux_at=NOW - _min(90),
        known_resets=[],
    )
    assert d.action == "scrape"
    assert "idle" in d.reason


def test_decide_rule3_boundary_tmux_exactly_14min() -> None:
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(120),
        last_tmux_at=NOW - _min(14),
        known_resets=[],
    )
    assert d.action == "scrape"


# ── decide_source: rule 4 (skip) ────────────────────────────────────


def test_decide_rule4_skip_when_tmux_recent() -> None:
    d = decide_source(
        now=NOW,
        jsonl_ts=NOW - _min(120),
        last_tmux_at=NOW - _min(10),
        known_resets=[],
    )
    assert d.action == "skip"


# ── state.json semantics: merge (jsonl) vs replace (scrape) ─────────


def _window(key: str, pct: int) -> QuotaWindow:
    return QuotaWindow(key=key, label=f"{key} limit", percent_used=pct)


def _state_with_spark() -> dict:
    return {
        "providers": {
            "codex": {
                "accounts": {
                    "default": {
                        "windows": {
                            "5h": {"label": "5h limit", "percent_used": 50, "resets_at": None},
                            "week": {"label": "Weekly limit", "percent_used": 90, "resets_at": None},
                            "5h-gpt-5-3-codex-spark": {
                                "label": "5h limit", "percent_used": 10, "resets_at": None,
                            },
                            "week-gpt-5-3-codex-spark": {
                                "label": "Weekly limit", "percent_used": 5, "resets_at": None,
                            },
                        }
                    }
                }
            }
        }
    }


def test_state_jsonl_result_merges_and_keeps_spark_keys() -> None:
    state = _state_with_spark()
    result = ScrapeOk(
        windows=[_window("5h", 60), _window("week", 91)],
        source="jsonl",
        fetched_at=NOW - _min(5),
    )
    apply_result_to_state(state, "codex", "default", result, NOW)
    windows = state["providers"]["codex"]["accounts"]["default"]["windows"]
    assert windows["5h"]["percent_used"] == 60
    assert windows["week"]["percent_used"] == 91
    # Spark sublimits carried forward (only the scrape can refresh them).
    assert windows["5h-gpt-5-3-codex-spark"]["percent_used"] == 10
    assert windows["week-gpt-5-3-codex-spark"]["percent_used"] == 5

    account = state["providers"]["codex"]["accounts"]["default"]
    assert account["source"] == "jsonl"
    assert account["fetched_at"] == (NOW - _min(5)).isoformat()
    assert account["last_scrape"] == NOW.isoformat()


def test_state_scrape_result_replaces_windows() -> None:
    state = _state_with_spark()
    result = ScrapeOk(windows=[_window("5h", 1), _window("week", 2)])
    apply_result_to_state(state, "codex", "default", result, NOW)
    windows = state["providers"]["codex"]["accounts"]["default"]["windows"]
    assert set(windows) == {"5h", "week"}
    account = state["providers"]["codex"]["accounts"]["default"]
    assert account["source"] == "scrape"
    assert account["fetched_at"] == NOW.isoformat()


def test_state_events_none_untouched_empty_list_clears() -> None:
    state = _state_with_spark()
    account = state["providers"]["codex"]["accounts"]["default"]
    account["last_events"] = [{"event_type": "reset", "window_key": "5h", "occurred_at": "x"}]
    result = ScrapeOk(windows=[_window("5h", 1)])
    apply_result_to_state(state, "codex", "default", result, NOW, events=None)
    assert len(account["last_events"]) == 1
    apply_result_to_state(state, "codex", "default", result, NOW, events=[])
    assert account["last_events"] == []


# ── CodexProvider end-to-end source selection ───────────────────────


def _write_rollout(codex_home: Path, ts: datetime, pct_5h: float = 25.0) -> None:
    day_dir = codex_home / "sessions" / "2026" / "07" / "05"
    day_dir.mkdir(parents=True, exist_ok=True)
    resets_5h = int((ts + timedelta(hours=2)).timestamp())
    resets_week = int((ts + timedelta(days=2)).timestamp())
    line = {
        "timestamp": ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "type": "event_msg",
        "payload": {
            "type": "token_count",
            "rate_limits": _session_rl(pct_5h, 80.0, resets_5h, resets_week),
        },
    }
    (day_dir / "rollout-2026-07-05T00-10-00-test.jsonl").write_text(
        json.dumps(line) + "\n"
    )


def _provider(tmp_path: Path) -> tuple[CodexProvider, Account]:
    codex_home = tmp_path / "codex-home"
    provider = CodexProvider(
        [AccountConfig(name="default", env={"CODEX_HOME": str(codex_home)})],
        state_dir=tmp_path / "state",
        state_json_path=tmp_path / "state" / "state.json",
    )
    account = Account(name="default", env={"CODEX_HOME": str(codex_home)})
    return provider, account


def test_provider_fresh_jsonl_no_tmux(tmp_path: Path, monkeypatch) -> None:
    provider, account = _provider(tmp_path)
    _write_rollout(tmp_path / "codex-home", datetime.now(timezone.utc) - _min(5))

    def _no_tmux(*args, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("tmux scrape must not run when jsonl is fresh")

    monkeypatch.setattr(provider, "_scrape_inner", _no_tmux)
    result = provider.scrape(account)
    assert isinstance(result, ScrapeOk)
    assert result.source == "jsonl"
    assert result.fetched_at is not None
    assert {w.key for w in result.windows} == {"5h", "week"}


def test_provider_stale_jsonl_recent_tmux_skips(tmp_path: Path, monkeypatch) -> None:
    provider, account = _provider(tmp_path)
    _write_rollout(tmp_path / "codex-home", datetime.now(timezone.utc) - _min(120))
    provider._write_tmux_marker("default", datetime.now(timezone.utc) - _min(10))
    # Rule 4 (skip) only holds while the STORED data is plausible: a window with a reset time.
    # (Implausible stored data is re-scraped, see tests/test_codex_scrape.py.)
    provider._state_json_path.parent.mkdir(parents=True, exist_ok=True)
    provider._state_json_path.write_text(
        json.dumps(
            {
                "providers": {
                    "codex": {
                        "accounts": {
                            "default": {
                                "windows": {
                                    "week": {
                                        "label": "Weekly · all models",
                                        "percent_used": 30,
                                        "resets_at": (datetime.now() + timedelta(days=3)).isoformat(),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        )
    )

    monkeypatch.setattr(
        provider,
        "_scrape_inner",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no tmux")),
    )
    result = provider.scrape(account)
    assert isinstance(result, ScrapeSkip)


def test_provider_idle_falls_back_to_tmux_and_writes_marker(
    tmp_path: Path, monkeypatch
) -> None:
    provider, account = _provider(tmp_path)
    # No jsonl at all, no marker -> rule 3 -> scrape.
    scraped = ScrapeOk(windows=[_window("5h", 42)])
    monkeypatch.setattr(provider, "_scrape_inner", lambda *a, **k: scraped)

    before = datetime.now(timezone.utc)
    result = provider.scrape(account)
    assert result is scraped
    marker = provider._read_tmux_marker("default")
    assert marker is not None and marker >= before - timedelta(seconds=5)


def test_provider_post_reset_triggers_tmux(tmp_path: Path, monkeypatch) -> None:
    """Stale jsonl whose resets_at passed >30 min ago, recent-ish tmux marker
    that is still OLDER than the reset -> post-reset scrape (rule 2)."""
    provider, account = _provider(tmp_path)
    now = datetime.now(timezone.utc)
    codex_home = tmp_path / "codex-home"
    day_dir = codex_home / "sessions" / "2026" / "07" / "05"
    day_dir.mkdir(parents=True)
    sample_ts = now - _min(180)
    reset_ts = int((now - _min(40)).timestamp())  # 5h window reset 40 min ago
    line = {
        "timestamp": sample_ts.isoformat().replace("+00:00", "Z"),
        "type": "event_msg",
        "payload": {
            "type": "token_count",
            "rate_limits": _session_rl(
                90.0, 50.0, reset_ts, int((now + timedelta(days=2)).timestamp())
            ),
        },
    }
    (day_dir / "rollout-2026-07-05T00-10-00-test.jsonl").write_text(
        json.dumps(line) + "\n"
    )
    # Last tmux scrape 50 min ago: the marker predates the reset (40 min ago) -> no data
    # since the reset. (With TMUX_IDLE_SEC = 14 min rule 3 would fire here too.)
    provider._write_tmux_marker("default", now - _min(50))

    scraped = ScrapeOk(windows=[_window("5h", 3)])
    calls: list[int] = []

    def _fake_scrape(*a, **k):
        calls.append(1)
        return scraped

    monkeypatch.setattr(provider, "_scrape_inner", _fake_scrape)
    result = provider.scrape(account)
    assert calls, "post-reset rule must trigger exactly one tmux scrape"
    assert result is scraped


def test_jsonl_classifies_by_window_minutes_not_position() -> None:
    """An account whose PRIMARY slot carries the weekly window must still land under "week".

    Seen live on 2026-09-07: primary = {used_percent 18, window_minutes 10080}, secondary = null.
    The old positional mapping filed that 18% under "5h" and left "week" empty — which silently
    blinds agentsuite's codex park/bounded gate, because codex_quota() reads windows["week"] and
    treats missing data as "warn + launch".
    """
    now = datetime(2026, 9, 7, 21, 25, 0)
    resets = int((now + timedelta(days=7)).timestamp())
    windows = parse_session_rate_limits(
        {
            "limit_id": "codex",
            "primary": {"used_percent": 18.0, "window_minutes": 10080, "resets_at": resets},
            "secondary": None,
        },
        now=now,
    )
    by_key = {w.key: w for w in windows}
    assert set(by_key) == {"week"}, by_key
    assert by_key["week"].percent_used == 18
    assert "week" in by_key["week"].label.lower() or "Weekly" in by_key["week"].label


def test_jsonl_falls_back_to_position_without_window_minutes() -> None:
    """Older payloads omit window_minutes entirely — keep the historical positional reading."""
    now = datetime(2026, 9, 7, 21, 25, 0)
    fut = int((now + timedelta(hours=2)).timestamp())
    windows = parse_session_rate_limits(
        {
            "primary": {"used_percent": 25.0, "resets_at": fut},
            "secondary": {"used_percent": 80.0, "resets_at": fut},
        },
        now=now,
    )
    by_key = {w.key: w.percent_used for w in windows}
    assert by_key == {"5h": 25, "week": 80}, by_key
