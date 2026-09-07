"""Grok Build provider -- scrapes the /usage modal via tmux.

Grok exposes its quota ONLY in the TUI: `/usage` (alias `/cost`) opens a modal
whose default view already carries the weekly window, so -- unlike codex's
`/status` -- no tab navigation is needed. There is no CLI/JSON path, and no
local rollout log to read, so this provider is scrape-only (cadence is owned by
the scheduler's `interval_minutes`, like claude's).
"""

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
)
from ai_quota.tmux import TmuxTimeout, tmux_session

log = logging.getLogger(__name__)

# The modal is drawn inside a box; strip the frame before parsing lines.
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_BORDER_RE = re.compile(r"^\s*[│|]?\s*(.*?)\s*[│|]?\s*$")
# "Weekly limit (SuperGrok)" / "Weekly limit (SuperGrok Heavy)" -- the label
# carries the plan name in parens, which we keep verbatim as the window label.
_WEEK_LABEL_RE = re.compile(r"^Weekly limit\b.*$")
# "░░░░  0%" / "████ 73%" -- a bar followed by the percentage USED.
_PCT_RE = re.compile(r"(\d{1,3})\s*%")
# "Resets: August 24, 15:01" -- full or short month name, day, 24h clock.
_RESET_RE = re.compile(
    r"^Resets:\s*([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{1,2}):(\d{2})\s*$",
    re.IGNORECASE,
)
# Free-tier accounts get an upgrade nag from /usage instead of the quota bars.
# Detect it so the operator sees "this account has no quota view" rather than a
# misleading "the modal never rendered".
_UPSELL_RE = re.compile(r"Unlock all features|Upgrade to SuperGrok", re.IGNORECASE)
# Either outcome means /usage was actually submitted -- stop pressing Enter.
_USAGE_SETTLED = r"Weekly limit|Unlock all features|Upgrade to SuperGrok"


def _strip(text: str) -> list[str]:
    """ANSI- and box-border-free lines of a captured pane."""
    lines = []
    for raw in _ANSI_RE.sub("", text).split("\n"):
        m = _BORDER_RE.match(raw)
        lines.append((m.group(1) if m else raw).strip())
    return lines


def _parse_reset(month: str, day: str, hour: str, minute: str,
                 *, now: datetime | None = None) -> datetime | None:
    """"August 24, 15:01" -> naive local datetime, inferring the year.

    Grok prints no year. A date well in the past means next year's reset (the
    weekly window rolls over the New Year boundary just like claude's)."""
    now = now or datetime.now()
    parsed_month = None
    for fmt, token in (("%B", month), ("%b", month[:3])):
        try:
            parsed_month = datetime.strptime(token, fmt).month
            break
        except ValueError:
            continue
    if parsed_month is None:
        return None
    try:
        dt = datetime(now.year, parsed_month, int(day), int(hour), int(minute))
    except ValueError:
        return None
    if dt < now - timedelta(days=1):
        dt = dt.replace(year=now.year + 1)
    return dt


def parse_usage_modal(text: str, *, now: datetime | None = None) -> list[QuotaWindow]:
    """Parse grok's /usage modal into quota windows.

    Emits at most one window, keyed "week" -- the only limit grok reports. The
    percentage is the value USED (grok shows a filled bar + "NN%"), and it is
    read from the first percentage AFTER the weekly label so a context-usage
    percentage elsewhere in the modal cannot be mistaken for it.
    """
    lines = _strip(text)
    windows: list[QuotaWindow] = []
    for i, line in enumerate(lines):
        if not _WEEK_LABEL_RE.match(line):
            continue
        percent: int | None = None
        resets_at: datetime | None = None
        raw_parts = [line]
        # The bar/percent and the reset line follow the label within a few rows.
        for follow in lines[i + 1:i + 7]:
            if not follow:
                continue
            if percent is None:
                m = _PCT_RE.search(follow)
                if m:
                    percent = min(int(m.group(1)), 100)
                    raw_parts.append(follow)
                    continue
            r = _RESET_RE.match(follow)
            if r:
                resets_at = _parse_reset(*r.groups(), now=now)
                raw_parts.append(follow)
                break
        if percent is None:
            continue
        windows.append(QuotaWindow(
            key="week",
            label=line,
            percent_used=percent,
            resets_at=resets_at,
            raw_text=" | ".join(raw_parts),
        ))
        break
    return windows


class GrokProvider:
    """Scrapes the grok TUI's /usage modal for the weekly SuperGrok window."""

    name = "grok"

    def __init__(self, accounts_config: list[AccountConfig]) -> None:
        self._accounts_config = accounts_config

    def accounts(self) -> list[Account]:
        return [Account(name=ac.name, env=ac.env, extra=ac.extra)
                for ac in self._accounts_config]

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult:
        try:
            return self._scrape_inner(account, timeout)
        except TmuxTimeout as exc:
            log.warning("grok: tmux timeout account=%s: %s", account.name, exc)
            return ScrapeErr(f"tmux-timeout: {exc}")
        except Exception as exc:  # noqa: BLE001 -- a provider must never crash the scheduler
            log.exception("grok: scrape failed account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

    def _scrape_inner(self, account: Account, timeout: int) -> ScrapeResult:
        with tmux_session("grok", env=account.env) as sess:
            # 1. Wait for the composer prompt. Grok's data-retention consent
            #    banner is non-blocking, so there is no trust dialog to answer.
            log.debug("grok: waiting for composer")
            sess.wait_for(r"[>❯]", timeout=timeout)

            # The prompt renders before the composer accepts keys -- let it
            # settle or the slash command is dropped.
            time.sleep(4)

            # 2. Open the usage modal. Its default view already shows the
            #    weekly limit, so no tab navigation is required.
            final_capture = ""
            for attempt in range(2):
                log.debug("grok: sending /usage (attempt %d)", attempt + 1)
                sess.send_text("/usage")
                # Grok >= 1.0.13 pops a slash-command autocomplete row the moment
                # "/usage" is typed. The first Enter only dismisses that row and
                # leaves the command sitting unsent in the composer, so a second
                # Enter is what actually submits it. The extra press is safe: on a
                # build without the popup it just submits an empty composer.
                sess.send_key("Enter")
                time.sleep(0.5)
                if not re.search(_USAGE_SETTLED, sess.capture()):
                    sess.send_key("Enter")
                try:
                    final_capture = sess.wait_for(_USAGE_SETTLED, timeout=30)
                    break
                except TmuxTimeout:
                    log.warning("grok: usage modal not visible (attempt %d)", attempt + 1)
                    time.sleep(2)
            if not final_capture:
                return ScrapeErr("usage-not-rendered")

            if _UPSELL_RE.search(final_capture) and not any(
                _WEEK_LABEL_RE.match(line) for line in _strip(final_capture)
            ):
                log.warning(
                    "grok: /usage showed the SuperGrok upsell -- account=%s has no "
                    "weekly-quota view (not on a paid plan?)", account.name,
                )
                return ScrapeErr("account-not-supergrok")

            # 3. The percentage renders a beat after the label -- re-capture
            #    until it parses, then give up rather than report a fake 0%.
            windows = parse_usage_modal(final_capture)
            deadline = time.time() + 15
            while not windows and time.time() < deadline:
                time.sleep(1)
                windows = parse_usage_modal(sess.capture())
            if not windows:
                log.warning("grok: no quota window parsed from capture")
                return ScrapeErr("parse-empty")

            log.info("grok: scraped week=%s%% account=%s",
                     windows[0].percent_used, account.name)
            return ScrapeOk(windows)
