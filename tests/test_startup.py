"""Shared startup-screen helpers (ai_quota.startup) and the reset_optional rule of
validate_scraped_windows. The per-provider behaviour lives in test_{codex,claude,antigravity}_scrape.py."""
from __future__ import annotations

import re
from datetime import datetime

import pytest

from ai_quota.providers.base import QuotaWindow, validate_scraped_windows
from ai_quota.startup import DIALOG_HINT_RE, find_blocking_menu, trust_accept_selected

from .scrape_helpers import fx

NOW = datetime(2026, 10, 11, 12, 0)


@pytest.mark.parametrize(
    "screen",
    [
        "› 1. Update now (runs `npm install -g x`)\n  2. Skip",
        "❯ 1. Dark mode ✔\n  2. Light mode",
        "  > 1. Yes, continue\n    2. No, quit",
    ],
)
def test_selected_numbered_row_is_a_blocking_menu(screen: str) -> None:
    assert find_blocking_menu(screen) is not None


@pytest.mark.parametrize(
    "screen",
    [
        fx("claude_composer.txt"),
        fx("agy_composer.txt"),
        fx("codex_composer_0162.txt"),
        # Notices an idle composer can carry; Escape would not clear them, so they must not count.
        "Update available! Run: claude update\n❯ \n  ? for shortcuts",
        "Usage limit has reset · press enter to continue\n❯ ",
        "Your answer was: 1. foo\n> ",
    ],
)
def test_idle_composer_is_not_a_menu(screen: str) -> None:
    assert find_blocking_menu(screen, DIALOG_HINT_RE) is None


def test_footer_hint_marks_a_dialog_only_when_asked_for() -> None:
    dialog = fx("agy_unknown_dialog.txt")
    assert find_blocking_menu(dialog) is None  # no numbered row, no provider markers
    assert "Esc to dismiss" in (find_blocking_menu(dialog, DIALOG_HINT_RE) or "")


def test_trust_accept_selected_needs_the_cursor_on_the_accept_row() -> None:
    accept = re.compile(r"yes,\s*i\s*trust", re.IGNORECASE)
    assert not trust_accept_selected(fx("claude_trust_prompt.txt"), accept)
    moved = fx("claude_trust_prompt.txt").replace("❯ No, exit", "  No, exit").replace(
        "  Yes, I trust", "❯ Yes, I trust"
    )
    assert trust_accept_selected(moved, accept)
    assert trust_accept_selected(moved.replace("❯ Yes", "\x1b[1m❯\x1b[0m Yes"), accept)


def test_validate_reset_optional_only_exempts_what_the_provider_names() -> None:
    idle = QuotaWindow("session", "Current session", 0, resets_at=None)
    running = QuotaWindow("week", "Current week", 42, resets_at=None)
    ok = QuotaWindow("week", "Current week", 42, resets_at=NOW)
    zero_ok = lambda w: w.percent_used == 0  # noqa: E731

    assert validate_scraped_windows([idle]) == "reset-unparsed: session"  # codex default: strict
    assert validate_scraped_windows([idle, ok], reset_optional=zero_ok) is None
    assert validate_scraped_windows([idle, running], reset_optional=zero_ok) == "reset-unparsed: week"
    # the percent range is never optional
    bad = QuotaWindow("week", "Current week", 120, resets_at=NOW)
    assert validate_scraped_windows([bad], reset_optional=lambda w: True).startswith("percent-out-of-range")
    assert validate_scraped_windows([], reset_optional=zero_ok) == "parse-empty"
