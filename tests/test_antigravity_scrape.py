"""Antigravity (agy) tmux scrape: startup-screen handling and rejection of half-parsed captures.

The scraper used to wait for "any prompt-ish text, or the 'Antigravity CLI' banner", sleep, then
type "/usage" and press Enter. It had no startup handling at all, while agy has a workspace-trust
dialog ("Do you trust the contents of this project?" -- "Yes, I trust this folder" / "No, exit")
and "Press Enter/Esc to dismiss" dialogs: the Enter answered whatever the first screen asked with
its pre-selected row. Now only the trust prompt is confirmed (cursor onto the accept row, then
Enter), update and unknown menus get Escape, and a scrape whose running window has no reset time
is rejected so the last good value stays.

Fixtures: the trust-prompt wording comes from the CLI's own strings; the update menu, sign-in
menu and what's-new dialog are synthetic.
"""
from __future__ import annotations

import pytest

from ai_quota.providers import antigravity
from ai_quota.providers.antigravity import AntigravityProvider
from ai_quota.providers.base import Account, ScrapeErr, ScrapeOk
from ai_quota.tmux import TmuxSessionGone

from .scrape_helpers import FakeSession, fast_sleep, fx, install, usage_after_enter

COMPOSER = fx("agy_composer.txt")
PANEL = fx("agy_usage_panel.txt")


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    fast_sleep(monkeypatch)


def _scrape(monkeypatch: pytest.MonkeyPatch, sess: FakeSession):
    install(monkeypatch, antigravity, sess)
    return AntigravityProvider([]).scrape(Account(name="default"), timeout=2)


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
    by_key = {w.key: w for w in result.windows}
    assert by_key["gemini-weekly"].percent_used == 28  # 72 % remaining
    assert by_key["claude-gpt-5h"].percent_used == 100  # disabled: hit the weekly limit
    assert sess.texts == ["/usage"] and sess.keys == ["Enter"]


# ── update menu: dismissed, never accepted ──────────────────────────


def test_update_menu_is_dismissed_never_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = FakeSession(fx("agy_update_prompt.txt"), _menu_then("Update now", "Escape"))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeOk)
    assert sess.keys[0] == "Escape"
    assert sess.keys.count("Enter") == 1 and sess.keys[-1] == "Enter"  # only the /usage Enter


def test_update_menu_that_will_not_go_away_fails_without_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = FakeSession(fx("agy_update_prompt.txt"))  # ignores every key
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeErr)
    assert result.reason.startswith("antigravity-blocked-by-prompt")
    assert "Enter" not in sess.keys and sess.texts == []


# ── trust prompt: accepted, and only on the accept row ──────────────


def test_trust_prompt_is_accepted_on_the_accept_row(monkeypatch: pytest.MonkeyPatch) -> None:
    ready = usage_after_enter(COMPOSER, PANEL)

    def on_key(sess: FakeSession, key: str) -> str:
        if "Do you trust the contents" in sess.screen:
            if key == "Down":
                return sess.screen.replace("❯ No, exit", "  No, exit").replace(
                    "  Yes, I trust this folder", "❯ Yes, I trust this folder"
                )
            assert key == "Enter"
            assert "❯ Yes, I trust this folder" in sess.screen, "Enter on 'No, exit'"
            return COMPOSER
        return ready(sess, key)

    sess = FakeSession(fx("agy_trust_prompt.txt"), on_key)
    assert isinstance(_scrape(monkeypatch, sess), ScrapeOk)
    assert sess.keys[:2] == ["Down", "Enter"]


def test_trust_prompt_with_accept_row_already_selected_needs_no_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preselected = (
        fx("agy_trust_prompt.txt")
        .replace("❯ No, exit", "  No, exit")
        .replace("  Yes, I trust this folder", "❯ Yes, I trust this folder")
    )
    ready = usage_after_enter(COMPOSER, PANEL)

    def on_key(sess: FakeSession, key: str) -> str:
        if "Do you trust the contents" in sess.screen:
            assert key == "Enter"
            return COMPOSER
        return ready(sess, key)

    sess = FakeSession(preselected, on_key)
    assert isinstance(_scrape(monkeypatch, sess), ScrapeOk)
    # trust Enter, then '/usage' typed once + its Enter (the old blind flow typed it twice)
    assert sess.keys == ["Enter", "Enter"] and sess.texts == ["/usage"]


def test_trust_prompt_without_selectable_accept_row_fails_without_enter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sess = FakeSession(fx("agy_trust_prompt.txt"))  # the cursor never leaves "No, exit"
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeErr) and result.reason == "trust-accept-not-selectable"
    assert "Enter" not in sess.keys and sess.texts == []


# ── unknown menus: Escape ───────────────────────────────────────────


@pytest.mark.parametrize(
    "fixture, marker",
    [("agy_unknown_menu.txt", "Continue with Google"), ("agy_unknown_dialog.txt", "What's new")],
)
def test_unknown_menu_is_escaped(monkeypatch: pytest.MonkeyPatch, fixture: str, marker: str) -> None:
    """A numbered picker (selected '❯ 1.' row) and an unnumbered 'Press Enter/Esc to dismiss' dialog."""
    sess = FakeSession(fx(fixture), _menu_then(marker, "Escape"))
    assert isinstance(_scrape(monkeypatch, sess), ScrapeOk)
    assert sess.keys[0] == "Escape"


def test_dismissible_notice_over_the_composer_is_escaped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seen live (2026-10-11): agy draws a '┃ esc to dismiss' notice next to the composer at
    startup. It is Escaped (twice there, the first one can be too early), not typed over."""
    notice = fx("agy_composer_notice.txt")
    presses: list[str] = []
    ready = usage_after_enter(COMPOSER, PANEL)

    def on_key(sess: FakeSession, key: str) -> str:
        if "esc to dismiss" in sess.screen:
            assert key == "Escape"
            presses.append(key)
            return sess.screen if len(presses) < 2 else COMPOSER  # the first Escape is ignored
        return ready(sess, key)

    sess = FakeSession(notice, on_key)
    assert isinstance(_scrape(monkeypatch, sess), ScrapeOk)
    assert sess.keys == ["Escape", "Escape", "Enter"] and sess.texts == ["/usage"]


def test_dialog_drawn_after_the_banner_is_caught_before_typing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The banner renders first; a menu is drawn while the composer settles. The screen is checked
    again after the settle pause, so '/usage' + Enter never reach the menu."""
    sess = FakeSession(COMPOSER, _menu_then("Update now", "Escape"))
    drawn: list[bool] = []

    def menu_pops_up_while_settling(seconds: float) -> None:
        if seconds >= antigravity._COMPOSER_SETTLE_SEC and not drawn:
            drawn.append(True)
            sess.screen = fx("agy_update_prompt.txt")

    fast_sleep(monkeypatch, hook=menu_pops_up_while_settling)
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeOk)
    assert sess.keys[0] == "Escape" and sess.texts == ["/usage"]


# ── half-parsed capture ─────────────────────────────────────────────


def test_half_parsed_scrape_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partly used 5h window (55 % used) without 'Refreshes in': only partly understood."""
    sess = FakeSession(COMPOSER, usage_after_enter(COMPOSER, fx("agy_usage_halfparsed.txt")))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeErr)
    assert result.reason == "reset-unparsed: gemini-5h"


def test_unstarted_windows_without_reset_are_a_valid_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """100 % remaining = window not started = no 'Refreshes in' (2538 of 2935 stored 5h readings).
    Rejecting that would freeze every idle window at its last reading."""
    sess = FakeSession(COMPOSER, usage_after_enter(COMPOSER, fx("agy_usage_idle.txt")))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeOk)
    by_key = {w.key: w for w in result.windows}
    assert by_key["gemini-5h"].percent_used == 0 and by_key["gemini-5h"].resets_at is None
    assert by_key["claude-gpt-weekly"].resets_at is not None


# ── dead session ────────────────────────────────────────────────────


def test_vanished_session_is_a_readable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = FakeSession(TmuxSessionGone("tmux session aq-x is gone (exit 1); the CLI inside exited early"))
    result = _scrape(monkeypatch, sess)
    assert isinstance(result, ScrapeErr)
    assert result.reason.startswith("tmux: ") and "exited early" in result.reason
