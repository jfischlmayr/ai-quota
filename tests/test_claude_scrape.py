"""Claude tmux scrape: startup-screen handling and rejection of half-parsed captures.

Same hazard as codex (06c8a7f): the scraper confirmed the first screen blindly. After a loose
"is a '>' on screen?" check it typed "/usage" and pressed Enter, i.e. answered WHATEVER menu the
first screen showed with its pre-selected row ("> 1. Update now" runs the installer and exits the
CLI mid-scrape). Now only the folder-trust prompt is confirmed (cursor onto "Yes, I trust this
folder" first, since "No, exit" is pre-highlighted), update and unknown menus get Escape, and a
scrape whose running window has no reset time is rejected so the last good value stays.

Fixtures: the trust-prompt wording comes from the CLI's own strings; the update menu, theme
picker and MCP dialog are synthetic.
"""
from __future__ import annotations

import pytest

from ai_quota.providers import claude
from ai_quota.providers.base import Account, ScrapeErr, ScrapeOk
from ai_quota.providers.claude import ClaudeProvider
from ai_quota.tmux import TmuxSessionGone

from .scrape_helpers import FakeSession, fast_sleep, fx, install, usage_after_enter

COMPOSER = fx("claude_composer.txt")
PANEL = fx("claude_usage_tab_permodel.txt")


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    fast_sleep(monkeypatch)


def _scrape(monkeypatch: pytest.MonkeyPatch, sess: FakeSession):
    install(monkeypatch, claude, sess)
    return ClaudeProvider([]).scrape(Account(name="default"), timeout=2)


def _menu_then(menu_marker: str, expected_key: str, panel: str = PANEL):
    """While *menu_marker* is on screen only *expected_key* is acceptable; it reveals the composer."""
    ready = usage_after_enter(COMPOSER, panel)

    def on_key(sess: FakeSession, key: str) -> str:
        if menu_marker in sess.screen:
            assert key == expected_key, f"{key} pressed on a menu that needs {expected_key}"
            return COMPOSER
        return ready(sess, key)

    return on_key


# ── happy path ──────────────────────────────────────────────────────


def test_ready_composer_goes_straight_to_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = FakeSession(COMPOSER, usage_after_enter(COMPOSER, PANEL))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeOk)
    assert {w.key: w.percent_used for w in result.windows} == {"session": 38, "week": 8}
    assert sess.texts == ["/usage"]
    assert sess.keys == ["Enter"]  # nothing pressed before the composer was verified


# ── update menu: dismissed, never accepted ──────────────────────────


def test_update_menu_is_dismissed_never_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = FakeSession(fx("claude_update_prompt.txt"), _menu_then("Update now", "Escape"))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeOk)
    assert sess.keys[0] == "Escape"
    assert sess.keys.count("Enter") == 1 and sess.keys[-1] == "Enter"  # only the /usage Enter


def test_update_menu_that_will_not_go_away_fails_without_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = FakeSession(fx("claude_update_prompt.txt"))  # ignores every key
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeErr)
    assert result.reason.startswith("claude-blocked-by-prompt")
    assert "Enter" not in sess.keys and sess.texts == []


def test_update_banner_does_not_stop_the_composer(monkeypatch: pytest.MonkeyPatch) -> None:
    """'Update available' as plain text next to an idle composer is a banner, not a menu."""
    banner = "Update available! Run: claude update\n" + COMPOSER
    sess = FakeSession(banner, usage_after_enter(banner, PANEL))
    assert isinstance(_scrape(monkeypatch, sess), ScrapeOk)
    assert "Escape" not in sess.keys


# ── trust prompt: accepted, and only on the accept row ──────────────


def test_trust_prompt_is_accepted_on_the_accept_row(monkeypatch: pytest.MonkeyPatch) -> None:
    ready = usage_after_enter(COMPOSER, PANEL)

    def on_key(sess: FakeSession, key: str) -> str:
        if "Quick safety check" in sess.screen:
            if key == "Down":
                return sess.screen.replace("❯ No, exit", "  No, exit").replace(
                    "  Yes, I trust this folder", "❯ Yes, I trust this folder"
                )
            assert key == "Enter"
            assert "❯ Yes, I trust this folder" in sess.screen, "Enter on 'No, exit'"
            return COMPOSER
        return ready(sess, key)

    sess = FakeSession(fx("claude_trust_prompt.txt"), on_key)
    assert isinstance(_scrape(monkeypatch, sess), ScrapeOk)
    assert sess.keys[:2] == ["Down", "Enter"]


def test_trust_prompt_without_selectable_accept_row_fails_without_enter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sess = FakeSession(fx("claude_trust_prompt.txt"))  # the cursor never leaves "No, exit"
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeErr) and result.reason == "trust-accept-not-selectable"
    assert "Enter" not in sess.keys


# ── unknown menus: Escape ───────────────────────────────────────────


@pytest.mark.parametrize(
    "fixture, marker",
    [("claude_unknown_menu.txt", "Dark mode"), ("claude_unknown_dialog.txt", "notes-server")],
)
def test_unknown_menu_is_escaped(monkeypatch: pytest.MonkeyPatch, fixture: str, marker: str) -> None:
    """A numbered picker (selected '❯ 1.' row) and an unnumbered dialog with a footer hint."""
    sess = FakeSession(fx(fixture), _menu_then(marker, "Escape"))
    assert isinstance(_scrape(monkeypatch, sess), ScrapeOk)
    assert sess.keys[0] == "Escape"


def test_dialog_drawn_after_the_banner_is_caught_before_typing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The composer marker renders first; a menu is drawn while the composer settles. The screen
    is checked again after the settle pause, so '/usage' + Enter never reach the menu."""
    sess = FakeSession(COMPOSER, _menu_then("Update now", "Escape"))
    drawn: list[bool] = []

    def menu_pops_up_while_settling(seconds: float) -> None:
        if seconds >= claude._COMPOSER_SETTLE_SEC and not drawn:
            drawn.append(True)
            sess.screen = fx("claude_update_prompt.txt")

    fast_sleep(monkeypatch, hook=menu_pops_up_while_settling)
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeOk)
    assert sess.keys[0] == "Escape" and sess.texts == ["/usage"]


# ── half-parsed capture ─────────────────────────────────────────────


def test_half_parsed_scrape_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A running window (42 % used) with no reset time: only partly understood -> not stored."""
    sess = FakeSession(COMPOSER, usage_after_enter(COMPOSER, fx("claude_usage_halfparsed.txt")))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeErr)
    assert result.reason == "reset-unparsed: session"


def test_idle_session_without_reset_is_a_valid_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """At 0 % used the session window has not started and Claude prints no 'Resets' line (62 of
    3185 stored readings). Rejecting it would freeze the stored session value at its last high
    reading, so it must pass."""
    sess = FakeSession(COMPOSER, usage_after_enter(COMPOSER, fx("claude_usage_idle.txt")))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeOk)
    by_key = {w.key: w for w in result.windows}
    assert by_key["session"].percent_used == 0 and by_key["session"].resets_at is None
    assert by_key["week"].resets_at is not None


# ── dead session ────────────────────────────────────────────────────


def test_vanished_session_is_a_readable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = FakeSession(TmuxSessionGone("tmux session aq-x is gone (exit 1); the CLI inside exited early"))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeErr)
    assert result.reason.startswith("tmux: ") and "exited early" in result.reason
