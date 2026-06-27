"""Claude Code provider -- scrapes /status Usage tab via tmux."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime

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

# Maps canonical key -> list of label fragments we look for (case-sensitive).
FIELD_KEYS: dict[str, list[str]] = {
    "session": ["Current session", "current session", "Session"],
    "week": ["Weekly Opus", "Weekly", "Week", "Current week (all", "Current week"],
    "week-sonnet": ["Weekly Sonnet", "Sonnet", "Sonnet only", "Current week (Sonnet"],
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def _classify_label(label: str) -> str | None:
    """Return the canonical key for a label line, or None."""
    lower = label.lower()
    # Most-specific first.
    for key in ("week-sonnet", "session", "week"):
        for fragment in FIELD_KEYS[key]:
            if fragment in label:
                # Guard: "Weekly Opus/Sonnet" or "all models" → "week", not "week-sonnet".
                if key == "week-sonnet" and ("Opus" in label or "all models" in lower):
                    continue
                # Guard: "Weekly Sonnet" / "Sonnet only" must not also match "week".
                if key == "week" and ("sonnet" in lower) and ("all" not in lower) and ("opus" not in lower):
                    continue
                return key
    return None


_PCT_RE = re.compile(r"(\d{1,3})%\s*used")
_RESETS_RE = re.compile(r"Resets?\s+(.+)", re.IGNORECASE)

# Progress-bar lines consist only of box-drawing, block chars, pipes, and whitespace.
_BAR_RE = re.compile(r"^[\s│╭╮╰╯─┌┐└┘├┤┬┴┼█░▓▒■□▪▫|]+$")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _parse_usage_tab(text: str) -> list[QuotaWindow]:
    """Parse captured pane text into QuotaWindow entries."""
    text = _strip_ansi(text)
    lines = text.splitlines()
    windows: list[QuotaWindow] = []

    i = 0
    while i < len(lines):
        pct_match = _PCT_RE.search(lines[i])
        if pct_match:
            percent = int(pct_match.group(1))

            # Look backwards for the label line, skipping blank/bar/chrome lines.
            label_line = ""
            for back in range(i - 1, max(i - 5, -1), -1):
                stripped = lines[back].strip()
                if not stripped:
                    continue
                if _PCT_RE.search(stripped):
                    continue
                if _BAR_RE.match(stripped):
                    continue
                # Strip surrounding box-drawing chrome (e.g. "│  label  │").
                inner = re.sub(r"^[│|]\s*", "", stripped)
                inner = re.sub(r"\s*[│|]$", "", inner).strip()
                if inner:
                    label_line = inner
                    break

            key = _classify_label(label_line)
            if key is None:
                log.warning("Could not classify label %r, skipping", label_line)
                i += 1
                continue

            # Look forward for a "Resets" line.
            resets_at: datetime | None = None
            raw_reset = ""
            for fwd in range(i + 1, min(i + 4, len(lines))):
                rm = _RESETS_RE.search(lines[fwd])
                if rm:
                    raw_reset = rm.group(1).strip()
                    resets_at = _try_parse_reset(raw_reset)
                    break

            raw_block = "\n".join(lines[max(0, i - 2) : min(len(lines), i + 3)])
            windows.append(
                QuotaWindow(
                    key=key,
                    label=label_line,
                    percent_used=percent,
                    resets_at=resets_at,
                    raw_text=raw_block,
                )
            )
        i += 1

    return windows


def _try_parse_reset(text: str) -> datetime | None:
    """Best-effort parse of the reset time string."""
    for fmt in (
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%b %d, %Y",
        "%b %d %Y",
    ):
        try:
            return datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
    # Try to find an ISO-ish date inside the text.
    m = re.search(r"\d{4}-\d{2}-\d{2}", text)
    if m:
        try:
            return datetime.strptime(m.group(0), "%Y-%m-%d")
        except ValueError:
            pass
    return None


class ClaudeProvider:
    name = "claude"

    def __init__(self, accounts_config: list[AccountConfig]) -> None:
        self._accounts_config = accounts_config

    def accounts(self) -> list[Account]:
        return [Account(name=ac.name, env=ac.env, extra=ac.extra) for ac in self._accounts_config]

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult:
        log.info("claude: scraping account=%s", account.name)
        try:
            return self._scrape_inner(account, timeout)
        except TmuxTimeout as exc:
            log.error("claude: tmux timeout account=%s err=%s", account.name, exc)
            return ScrapeErr(f"timeout: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("claude: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

    def _scrape_inner(self, account: Account, timeout: int) -> ScrapeResult:
        with tmux_session("claude", env=account.env) as sess:
            # 1. Wait for either trust prompt or input box.
            log.debug("claude: waiting for initial prompt")
            capture = sess.wait_for(r"trust|[>❯]", timeout=timeout)

            # 2. If trust prompt, press Enter to accept.
            if "trust" in capture.lower():
                log.info("claude: trust prompt detected, accepting")
                sess.send_key("Enter")
                sess.wait_for(r"[>❯]", timeout=timeout)

            # The prompt marker renders BEFORE the input box accepts keys — let it settle
            # so the slash command is not dropped.
            time.sleep(4)

            # 3. Open the dedicated usage panel directly (/usage — no /status + Right-nav),
            #    retrying once if the panel does not take.
            final_capture = ""
            for attempt in range(2):
                log.debug("claude: sending /usage (attempt %d)", attempt + 1)
                sess.send_text("/usage")
                sess.send_key("Enter")
                try:
                    final_capture = sess.wait_for(r"%\s*used", timeout=40)
                    break
                except TmuxTimeout:
                    log.warning("claude: usage panel not visible (attempt %d)", attempt + 1)
                    time.sleep(2)
            if not final_capture:
                return ScrapeErr("usage-not-rendered")
            log.debug("claude: captured %d chars", len(final_capture))

            # 5. Parse.
            windows = _parse_usage_tab(final_capture)
            if not windows:
                log.warning("claude: no quota windows parsed from capture")
                return ScrapeErr("parse-empty")

            log.info(
                "claude: scraped %d windows account=%s keys=%s",
                len(windows),
                account.name,
                [w.key for w in windows],
            )
            return ScrapeOk(windows)
