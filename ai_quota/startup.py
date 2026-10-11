"""Startup-screen handling shared by the tmux-driven providers (codex, claude, antigravity).

A scraped CLI opens with whatever it wants a decision on: "trust this folder", an "Update
available" menu, a changelog dialog. Pressing Enter blindly on such a screen accepts the
PRE-SELECTED row -- "> 1. Update now" runs the installer, the CLI exits mid-scrape, and every
later scrape dies (codex, 2026-10: four days of "capture-pane exit 1"). The rules, for every
provider:

* "ready" means a composer is on screen AND no blocking menu is. A menu cursor ("> 1. ...",
  "❯ Yes, I trust ...") looks exactly like a composer prompt, so "a '>' is on screen" proves
  nothing; menus are checked first.
* Only the provider's own trust prompt is confirmed, through that provider's accept routine.
* Update menus and every unknown menu are dismissed with Escape and never accepted. A menu that
  will not go away is a failed scrape (readable reason), not a reason to press Enter.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable

from ai_quota.tmux import TmuxTimeout

log = logging.getLogger(__name__)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

# A selected, numbered menu row ("› 1. Update now ...", "❯ 1. Yes, continue"): the CLI is blocked
# on a prompt and the composer is NOT ready.
MENU_SELECTED_RE = re.compile(r"(?m)^\s*[›❯>]\s*\d+\.\s")
# Footer hints that only blocking dialogs print, for dialogs whose rows are not numbered
# (antigravity: "Press Enter/Esc to dismiss"; claude: "Enter to confirm"). Deliberately short:
# an idle composer can carry notices like "press enter to continue" (claude, after a usage limit
# reset) that Escape would not clear, and mistaking those for a dialog would fail the scrape.
DIALOG_HINT_RE = re.compile(r"Esc to dismiss|Enter to confirm", re.IGNORECASE)
UPDATE_PROMPT_RE = re.compile(r"Update available|Update now", re.IGNORECASE)

# The cursor of a menu row, as printed by the TUI frameworks the CLIs use.
_CURSOR_RE = re.compile(r"^\s*[>❯›]")

STARTUP_MAX_PROMPT_ACTIONS = 6
STARTUP_MAX_SAME_PROMPT = 3

# accept_trust(session, plain_screen_text) -> None when the prompt was answered, else a
# ScrapeErr reason (nothing may have been confirmed in that case).
AcceptTrust = Callable[[Any, str], "str | None"]


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def wait_plain(
    sess: Any,
    pattern: "re.Pattern[str] | Callable[[str], Any]",
    timeout: float,
    interval: float = 0.5,
) -> str:
    """Poll the pane until *pattern* (compiled regex or predicate) matches the ANSI-stripped text.

    Session.wait_for() matches the raw capture (``-e``, escape sequences included), where a
    line-anchored pattern like "^\\s*›" fails behind a colour code. Returns the plain text.
    """
    match = pattern.search if hasattr(pattern, "search") else pattern
    deadline = time.monotonic() + timeout
    while True:
        text = strip_ansi(sess.capture())
        if match(text):
            return text
        if time.monotonic() >= deadline:
            raise TmuxTimeout(f"Timed out after {timeout}s waiting for {pattern!r}")
        time.sleep(interval)


def _line_at(text: str, start: int, end: int) -> str:
    begin = text.rfind("\n", 0, start) + 1
    stop = text.find("\n", end)
    return text[begin : stop if stop != -1 else len(text)].strip()[:80]


def find_blocking_menu(text: str, menu_re: "re.Pattern[str] | None" = None) -> str | None:
    """The line that proves a blocking menu is on screen, else None.

    A selected numbered row always counts; *menu_re* adds the provider's own dialog markers
    (trust prompt text, "Enter/Esc to dismiss" style footers) for menus without numbered rows.
    """
    m = MENU_SELECTED_RE.search(text)
    if m:
        return _line_at(text, m.start(), m.end())
    if menu_re is not None:
        m = menu_re.search(text)
        if m:
            return _line_at(text, m.start(), m.end())
    return None


def clear_startup_prompts(
    sess: Any,
    *,
    name: str,
    timeout: float,
    composer_re: "re.Pattern[str]",
    trust_re: "re.Pattern[str]",
    accept_trust: AcceptTrust,
    menu_re: "re.Pattern[str] | None" = None,
    settle: float = 0.0,
    max_actions: int = STARTUP_MAX_PROMPT_ACTIONS,
    max_same: int = STARTUP_MAX_SAME_PROMPT,
) -> str | None:
    """Get the CLI to an idle composer. Returns None when ready, else a ScrapeErr reason.

    Per screen: trust prompt -> ``accept_trust``; update menu or any other menu -> Escape. Nothing
    else is ever confirmed. ``settle`` (seconds) is the time the composer needs before it accepts
    keys: the screen is then looked at ONCE MORE, because a dialog may be drawn after the banner
    that made the composer look ready, and the caller's next keys are "/usage" + Enter.
    """
    last_menu = ""
    same = 0
    actions = 0
    settled = settle <= 0
    while actions < max_actions:
        text = wait_plain(
            sess,
            lambda t: bool(find_blocking_menu(t, menu_re) or composer_re.search(t)),
            timeout,
        )
        menu = find_blocking_menu(text, menu_re)
        if menu is None:
            if settled:
                return None
            time.sleep(settle)
            settled = True
            continue
        same = same + 1 if menu == last_menu else 1
        last_menu = menu
        if same > max_same:
            return f"{name}-blocked-by-prompt: {menu}"
        key: str | None = "Escape"
        # An "Update available" text elsewhere on the screen is a banner, not a reason to dismiss
        # the trust dialog; only a menu whose own line is the update row is an update menu.
        if trust_re.search(text) and UPDATE_PROMPT_RE.search(menu) is None:
            log.info("%s: trust prompt detected, accepting", name)
            problem = accept_trust(sess, text)
            if problem:
                log.error("%s: %s", name, problem)
                return problem
            key = None  # accept_trust already pressed the confirming key
        elif UPDATE_PROMPT_RE.search(text):
            log.warning("%s: update prompt on startup, skipping it with Escape (never accepted)", name)
        else:
            log.warning("%s: unexpected startup prompt %r, dismissing with Escape", name, menu)
        if key is not None:
            sess.send_key(key)
        actions += 1
        settled = settle <= 0
        time.sleep(1.0)
    return f"{name}-blocked-by-prompt: {last_menu}"


def trust_accept_selected(capture: str, accept_re: "re.Pattern[str]") -> bool:
    """True if the menu cursor sits on the row matching *accept_re* (ANSI is ignored)."""
    for line in strip_ansi(capture).splitlines():
        if _CURSOR_RE.match(line) and accept_re.search(line):
            return True
    return False


def select_and_confirm(
    sess: Any,
    text: str,
    accept_re: "re.Pattern[str]",
    *,
    not_selectable: str,
    max_moves: int = 4,
    pause: float = 0.3,
) -> str | None:
    """Trust menus may pre-highlight "No, exit": move the cursor onto the accept row first, press
    Enter only once it is there. Returns None when confirmed, else *not_selectable* (no Enter)."""
    capture = text
    moves = 0
    while not trust_accept_selected(capture, accept_re) and moves < max_moves:
        sess.send_key("Down")
        time.sleep(pause)
        capture = sess.capture()
        moves += 1
    if not trust_accept_selected(capture, accept_re):
        return not_selectable
    sess.send_key("Enter")
    return None
