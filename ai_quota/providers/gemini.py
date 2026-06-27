"""Gemini CLI provider -- scrapes quota from the status bar or /stats model via tmux."""
from __future__ import annotations

import logging
import re
import time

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

PLAN_DAILY_LIMITS: dict[str, int] = {
    "free": 1000,
    "ai-pro": 1500,
    "ai-ultra": 2000,
}

DEFAULT_PLAN = "ai-pro"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

_REQ_COUNT_RE = re.compile(
    r"(?P<tier>Pro|Flash)\b.*?(?P<count>\d[\d,]*)\s*(?:requests?|reqs?)",
    re.IGNORECASE,
)

_REQ_COUNT_ALT_RE = re.compile(
    r"(?P<count>\d[\d,]*)\s*(?:requests?|reqs?)\s*.*?(?P<tier>Pro|Flash)",
    re.IGNORECASE,
)

_TOKEN_TOTAL_RE = re.compile(
    r"(?:total(?:\s+session)?|session)\s+tokens?\s*[:=]?\s*(?P<count>\d[\d,]*)",
    re.IGNORECASE,
)
_INPUT_TOKENS_RE = re.compile(r"input\s*(?:tokens?)?\s*[:=]?\s*(?P<count>\d[\d,]*)", re.IGNORECASE)
_OUTPUT_TOKENS_RE = re.compile(r"output\s*(?:tokens?)?\s*[:=]?\s*(?P<count>\d[\d,]*)", re.IGNORECASE)

# Status bar quota pattern: "X% used" in the last few lines of the pane.
_STATUS_BAR_PCT_RE = re.compile(r"(\d{1,3})%\s*used", re.IGNORECASE)


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _parse_int(s: str) -> int:
    return int(s.replace(",", ""))


def _pct(used: int, limit: int) -> int:
    if limit <= 0:
        return 0
    return min(round(used * 100 / limit), 100)


def _parse_status_bar(text: str) -> list[QuotaWindow]:
    """Parse quota percentage from the Gemini CLI status bar."""
    text = _strip_ansi(text)
    # The status bar sits at the bottom of the content area, but the tmux
    # pane may have many trailing blank lines.  Search the last non-empty lines.
    non_empty = [l for l in text.splitlines() if l.strip()]
    status_area = "\n".join(non_empty[-5:]) if len(non_empty) > 5 else text

    m = _STATUS_BAR_PCT_RE.search(status_area)
    if not m:
        return []

    percent = int(m.group(1))
    return [
        QuotaWindow(
            key="daily-quota",
            label=f"Daily quota ({percent}% used)",
            percent_used=percent,
            raw_text=f"quota {percent}% used",
        )
    ]


def _parse_stats(text: str, plan: str) -> list[QuotaWindow]:
    """Parse Gemini /stats model output (detailed breakdown)."""
    daily_limit = PLAN_DAILY_LIMITS.get(plan, PLAN_DAILY_LIMITS[DEFAULT_PLAN])
    windows: list[QuotaWindow] = []

    tier_counts: dict[str, int] = {}
    for m in _REQ_COUNT_RE.finditer(text):
        tier = m.group("tier").capitalize()
        tier_counts.setdefault(tier, _parse_int(m.group("count")))

    if not tier_counts:
        for m in _REQ_COUNT_ALT_RE.finditer(text):
            tier = m.group("tier").capitalize()
            tier_counts.setdefault(tier, _parse_int(m.group("count")))

    if "Pro" in tier_counts:
        count = tier_counts["Pro"]
        windows.append(
            QuotaWindow(
                key="daily-requests-pro",
                label=f"Daily Pro requests ({count}/{daily_limit})",
                percent_used=_pct(count, daily_limit),
                raw_text=f"Pro: {count} requests",
            )
        )

    if "Flash" in tier_counts:
        count = tier_counts["Flash"]
        windows.append(
            QuotaWindow(
                key="daily-requests-flash",
                label=f"Daily Flash requests ({count}/{daily_limit})",
                percent_used=_pct(count, daily_limit),
                raw_text=f"Flash: {count} requests",
            )
        )

    total_tokens: int | None = None
    tm = _TOKEN_TOTAL_RE.search(text)
    if tm:
        total_tokens = _parse_int(tm.group("count"))
    else:
        inp = _INPUT_TOKENS_RE.search(text)
        out = _OUTPUT_TOKENS_RE.search(text)
        if inp and out:
            total_tokens = _parse_int(inp.group("count")) + _parse_int(out.group("count"))

    if total_tokens is not None:
        windows.append(
            QuotaWindow(
                key="session-tokens",
                label=f"Session tokens ({total_tokens:,})",
                percent_used=0,
                raw_text=f"Total tokens: {total_tokens}",
            )
        )

    return windows


class GeminiProvider:
    name = "gemini"

    def __init__(self, accounts_config: list[AccountConfig]) -> None:
        self._accounts_config = accounts_config

    def accounts(self) -> list[Account]:
        return [
            Account(name=ac.name, env=ac.env, extra=ac.extra)
            for ac in self._accounts_config
        ]

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult:
        log.info("gemini: scraping account=%s", account.name)
        try:
            return self._scrape_inner(account, timeout)
        except TmuxTimeout as exc:
            log.error("gemini: tmux timeout account=%s err=%s", account.name, exc)
            return ScrapeErr(f"timeout: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("gemini: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

    def _scrape_inner(self, account: Account, timeout: int) -> ScrapeResult:
        plan = account.extra.get("plan", DEFAULT_PLAN)

        with tmux_session("gemini", env=account.env) as sess:
            # 1. Wait for input prompt.
            log.debug("gemini: waiting for input prompt")
            sess.wait_for(r"[>❯]|gemini|\$", timeout=timeout)

            # Let the status bar fully render.
            time.sleep(1)

            # 2. Try parsing quota from the status bar (no commands needed).
            initial_capture = sess.capture()
            log.debug("gemini: captured %d chars from initial pane", len(initial_capture))

            windows = _parse_status_bar(initial_capture)
            if windows:
                log.info(
                    "gemini: scraped %d windows from status bar account=%s keys=%s",
                    len(windows),
                    account.name,
                    [w.key for w in windows],
                )
                return ScrapeOk(windows)

            # 3. Fall back to /stats model for detailed breakdown.
            log.debug("gemini: no status bar data, trying /stats model")
            sess.send_text("/stats model")
            sess.send_key("Enter")

            try:
                sess.wait_for(
                    r"token|request|usage",
                    timeout=min(timeout, 30),
                )
            except TmuxTimeout:
                log.warning("gemini: stats output never appeared")
                return ScrapeErr("gemini-stats-not-loaded")

            final_capture = sess.capture()
            log.debug("gemini: captured %d chars from stats", len(final_capture))

            windows = _parse_stats(final_capture, plan)

            if not windows:
                log.warning("gemini: no quota windows parsed from capture")
                return ScrapeErr("parse-empty")

            log.info(
                "gemini: scraped %d windows account=%s keys=%s",
                len(windows),
                account.name,
                [w.key for w in windows],
            )
            return ScrapeOk(windows)
