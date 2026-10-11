"""Antigravity CLI provider -- scrapes the `/usage` Models & Quota panel via tmux.

The `agy` CLI has no usage subcommand, but its interactive `/usage` slash command opens
a "Models & Quota" panel with per-model-group Weekly + Five Hour limits. The panel shows
the percentage REMAINING (a full bar = lots of quota left); we convert to percent_used.
Consumes no quota (reads a status panel, sends no prompt)."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta

from ai_quota.config import AccountConfig
from ai_quota.providers.base import (
    Account,
    QuotaWindow,
    ScrapeErr,
    ScrapeOk,
    ScrapeResult,
    validate_scraped_windows,
)
from ai_quota.startup import DIALOG_HINT_RE, clear_startup_prompts, select_and_confirm
from ai_quota.tmux import TmuxError, TmuxTimeout, tmux_session

log = logging.getLogger(__name__)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_REFRESH_RE = re.compile(r"Refreshes? in\s+(.+?)(?:\s*$)", re.IGNORECASE)

# Group header line -> (key prefix, human label).
_GROUPS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"GEMINI MODELS", re.IGNORECASE), "gemini", "Gemini"),
    (re.compile(r"CLAUDE AND GPT MODELS", re.IGNORECASE), "claude-gpt", "Claude/GPT"),
]
# Limit row label -> (key suffix, human suffix).
_LIMITS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"Weekly Limit", re.IGNORECASE), "weekly", "weekly"),
    (re.compile(r"Five[- ]?Hour Limit", re.IGNORECASE), "5h", "5h"),
]


# Startup screens (see ai_quota.startup for the rules). agy has a workspace-trust dialog ("Do you
# trust the contents of this project?" / "Yes, I trust this folder" / "No, exit") and
# "Press Enter/Esc to dismiss" dialogs; the first thing this scraper used to do was type "/usage"
# and press Enter, i.e. answer whatever the first screen asked with its pre-selected row.
_TRUST_ACCEPT_RE = re.compile(r"yes,\s*i\s*trust", re.IGNORECASE)
_TRUST_RE = re.compile(r"do you trust the contents|yes,\s*i\s*trust", re.IGNORECASE)
# The trust dialog's rows are not numbered, so it is a blocking menu in its own right.
_MENU_RE = re.compile(f"{_TRUST_RE.pattern}|{DIALOG_HINT_RE.pattern}", re.IGNORECASE)
# Something is drawn: the footer hint, a prompt marker at the end of the screen, or the banner.
# The banner renders BEFORE the input box accepts keys (and possibly together with a dialog), so
# this alone proves nothing; startup checks for blocking menus first and re-checks after settling.
_COMPOSER_RE = re.compile(r"\? for shortcuts|[>❯]\s*$|Antigravity CLI")
_COMPOSER_SETTLE_SEC = 3.0


def _accept_trust(sess: object, text: str) -> str | None:
    return select_and_confirm(
        sess, text, _TRUST_ACCEPT_RE, not_selectable="trust-accept-not-selectable"
    )


def _reset_optional(window: QuotaWindow) -> bool:
    """agy prints no "Refreshes in" for a window that has not started (100 % remaining) nor for a
    5h row that is "Disabled: hit your weekly limit" (counted as 100 % used): 2538 of 2935 stored
    5h readings had none. A PARTLY used window (1..99 %) is running and always has one."""
    return window.percent_used in (0, 100)


# Relative duration tokens in "Refreshes in 122h 36m" / "4h 40m" / "37m" / "2d 3h".
_DURATION_TOKEN_RE = re.compile(r"(\d+)\s*([dhm])", re.IGNORECASE)


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _parse_refresh_delta(text: str, *, now: datetime | None = None) -> datetime | None:
    """Convert Antigravity's relative 'refreshes in 122h 36m' into an absolute time."""
    tokens = _DURATION_TOKEN_RE.findall(text)
    if not tokens:
        return None
    unit_seconds = {"d": 86400, "h": 3600, "m": 60}
    total = sum(int(value) * unit_seconds[unit.lower()] for value, unit in tokens)
    if total <= 0:
        return None
    # Source granularity is minutes; drop spurious sub-minute precision.
    reset = (now or datetime.now()) + timedelta(seconds=total)
    return reset.replace(second=0, microsecond=0)


def _parse_usage_panel(text: str) -> list[QuotaWindow]:
    """Parse the agy `/usage` Models & Quota panel into QuotaWindow entries.

    The shown percentage is REMAINING; percent_used = 100 - remaining. A "Disabled: ...
    hit your weekly limit" 5h row counts as fully used (100%)."""
    lines = _strip_ansi(text).splitlines()
    windows: list[QuotaWindow] = []
    group_key = group_label = None

    for i, line in enumerate(lines):
        for pat, key, label in _GROUPS:
            if pat.search(line):
                group_key, group_label = key, label
                break
        if group_key is None:
            continue

        for pat, suffix, hsuffix in _LIMITS:
            if not pat.search(line):
                continue
            # Scan the next few lines for the percentage / disabled state.
            block = lines[i + 1 : i + 4]
            disabled = any("disabled" in b.lower() and "weekly limit" in b.lower() for b in block)
            pct_m = next((m for b in block for m in [_PCT_RE.search(b)] if m), None)
            if disabled and pct_m is None:
                percent_used = 100
            elif pct_m is not None:
                remaining = float(pct_m.group(1))
                percent_used = max(0, min(100, round(100 - remaining)))
            else:
                continue
            reset_raw = ""
            for b in block:
                rm = _REFRESH_RE.search(b)
                if rm:
                    reset_raw = rm.group(1).strip()
                    break
            windows.append(
                QuotaWindow(
                    key=f"{group_key}-{suffix}",
                    label=f"{group_label} {hsuffix} limit",
                    percent_used=percent_used,
                    resets_at=_parse_refresh_delta(reset_raw) if reset_raw else None,
                    raw_text=(f"refreshes in {reset_raw}" if reset_raw else line.strip()),
                )
            )

    return windows


class AntigravityProvider:
    name = "antigravity"

    def __init__(self, accounts_config: list[AccountConfig]) -> None:
        self._accounts_config = accounts_config

    def accounts(self) -> list[Account]:
        return [Account(name=ac.name, env=ac.env, extra=ac.extra) for ac in self._accounts_config]

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult:
        log.info("antigravity: scraping account=%s", account.name)
        try:
            return self._scrape_inner(account, timeout)
        except TmuxTimeout as exc:
            log.error("antigravity: tmux timeout account=%s err=%s", account.name, exc)
            return ScrapeErr(f"timeout: {exc}")
        except TmuxError as exc:
            log.error("antigravity: tmux error account=%s err=%s", account.name, exc)
            return ScrapeErr(f"tmux: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("antigravity: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

    def _scrape_inner(self, account: Account, timeout: int) -> ScrapeResult:
        with tmux_session("agy", env=account.env) as sess:
            # 1. Get past blocking startup screens (trust prompt -> confirm, any other dialog ->
            #    Escape), then wait for input readiness: the banner renders BEFORE the input box
            #    accepts keys, so settle, and look at the screen once more before typing.
            blocked = clear_startup_prompts(
                sess,
                name="antigravity",
                timeout=timeout,
                composer_re=_COMPOSER_RE,
                trust_re=_TRUST_RE,
                accept_trust=_accept_trust,
                menu_re=_MENU_RE,
                settle=_COMPOSER_SETTLE_SEC,
            )
            if blocked:
                log.warning("antigravity: %s", blocked)
                return ScrapeErr(blocked)

            # 2. Open the usage panel (retry once if it doesn't take).
            capture = ""
            for attempt in range(2):
                sess.send_text("/usage")
                sess.send_key("Enter")
                try:
                    capture = sess.wait_for(r"Weekly Limit|Models & Quota", timeout=30)
                    break
                except TmuxTimeout:
                    log.warning("antigravity: usage panel not visible (attempt %d)", attempt + 1)
                    time.sleep(2)
            if not capture:
                return ScrapeErr("usage-not-rendered")

            windows = _parse_usage_panel(capture)
            if not windows:
                log.warning("antigravity: no quota windows parsed from capture")
                return ScrapeErr("parse-empty")
            problem = validate_scraped_windows(windows, reset_optional=_reset_optional)
            if problem:
                log.warning(
                    "antigravity: scrape rejected (%s), keeping last stored values; rows: %s",
                    problem,
                    [(w.key, w.percent_used, w.resets_at is not None) for w in windows],
                )
                return ScrapeErr(problem)

            log.info(
                "antigravity: scraped %d windows account=%s keys=%s",
                len(windows),
                account.name,
                [w.key for w in windows],
            )
            return ScrapeOk(windows)
