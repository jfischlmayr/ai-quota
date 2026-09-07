"""GrokProvider parser tests -- pure text in, quota windows out (no tmux)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from ai_quota.config import AccountConfig
from ai_quota.providers.grok import (
    _UPSELL_RE,
    _WEEK_LABEL_RE,
    GrokProvider,
    _strip,
    parse_usage_modal,
)
from ai_quota.storage import apply_result_to_state
from ai_quota.providers.base import ScrapeOk

FIXTURES = Path(__file__).parent / "fixtures"
# Captured from grok 1.0.4's /usage modal (SuperGrok, week at 0%).
NOW = datetime(2026, 8, 17, 12, 0, 0)


def _fixture() -> str:
    return (FIXTURES / "grok_usage_tab.txt").read_text()


def test_parses_live_fixture():
    windows = parse_usage_modal(_fixture(), now=NOW)
    assert len(windows) == 1
    w = windows[0]
    assert w.key == "week"
    assert w.percent_used == 0
    assert "SuperGrok" in w.label
    assert w.resets_at == datetime(2026, 8, 24, 15, 1)


def test_parses_nonzero_percent_and_short_month():
    text = (
        "  │  Weekly limit (SuperGrok)                     │\n"
        "  │  ████████████░░░░░░░░  73%                    │\n"
        "  │  Resets: Sep 3, 09:30                         │\n"
    )
    w = parse_usage_modal(text, now=NOW)[0]
    assert w.percent_used == 73
    assert w.resets_at == datetime(2026, 9, 3, 9, 30)


def test_missing_reset_line_yields_none():
    text = (
        "  │  Weekly limit (SuperGrok)   │\n"
        "  │  ░░░░░░░░  12%              │\n"
        "  │  Session usage: none        │\n"
    )
    w = parse_usage_modal(text, now=NOW)[0]
    assert w.percent_used == 12
    assert w.resets_at is None


def test_reset_in_the_past_rolls_to_next_year():
    """Grok prints no year; a date well behind `now` is next year's reset."""
    text = (
        "Weekly limit (SuperGrok)\n"
        "░░  5%\n"
        "Resets: January 4, 08:00\n"
    )
    w = parse_usage_modal(text, now=NOW)[0]
    assert w.resets_at == datetime(2027, 1, 4, 8, 0)


def test_context_percentage_does_not_leak_into_the_week():
    """A percentage BEFORE the weekly label must not be picked up as the week."""
    text = (
        "Context usage  Usage limit  Session info\n"
        "Context: 42%\n"
        "Weekly limit (SuperGrok)\n"
        "░░  7%\n"
    )
    w = parse_usage_modal(text, now=NOW)[0]
    assert w.percent_used == 7


@pytest.mark.parametrize("text", ["", "no limits here", "Weekly limit (SuperGrok)\n"])
def test_garbage_yields_no_windows(text):
    assert parse_usage_modal(text, now=NOW) == []


def test_accounts_come_from_config():
    p = GrokProvider([AccountConfig(name="default", env={}, extra={})])
    assert p.name == "grok"
    assert [a.name for a in p.accounts()] == ["default"]


def test_state_shape_is_what_the_manager_reads():
    """manager.py's grok_quota() reads providers.grok.accounts.<a>.windows.week."""
    state: dict = {}
    windows = parse_usage_modal(_fixture(), now=NOW)
    apply_result_to_state(
        state, "grok", "default", ScrapeOk(windows), datetime(2026, 8, 17, 12, 0, 0))
    week = state["providers"]["grok"]["accounts"]["default"]["windows"]["week"]
    assert week["percent_used"] == 0
    assert week["resets_at"].startswith("2026-08-24T15:01")


# --- free-tier upsell -------------------------------------------------------
# A non-SuperGrok account gets this instead of the weekly-limit bars; it must be
# reported as "account-not-supergrok", not as a generic "modal never rendered".

_UPSELL_CAPTURE = """Unlock all features with SuperGrok.
1 (o) Upgrade to SuperGrok        For everyday coding and productivity tasks
2 (o) Upgrade to SuperGrok Plus   Significantly higher usage and rate limits
3 (o) Upgrade to SuperGrok Heavy  Get the most out of Grok Build.
"""


def test_upsell_is_detected():
    assert _UPSELL_RE.search(_UPSELL_CAPTURE)


def test_upsell_has_no_weekly_window():
    assert not any(_WEEK_LABEL_RE.match(l) for l in _strip(_UPSELL_CAPTURE))
    assert parse_usage_modal(_UPSELL_CAPTURE) == []


def test_real_usage_modal_is_not_flagged_as_upsell():
    text = (FIXTURES / "grok_usage_tab.txt").read_text()
    assert any(_WEEK_LABEL_RE.match(l) for l in _strip(text))
