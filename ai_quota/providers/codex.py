"""Codex CLI provider -- scrapes /status via tmux."""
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

FIELD_KEYS: dict[str, list[str]] = {
    "5h": ["5h", "5-hour", "5 hour", "5-Hour"],
    "week": ["Weekly", "weekly", "Week", "week"],
    "code-review-week": [
        "Code Review Weekly",
        "Code review weekly",
        "code review",
        "Code Review",
    ],
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

# Matches "X% left" or "X% used" anywhere in a line.
_PCT_RE = re.compile(r"(\d{1,3})%\s*(left|used)", re.IGNORECASE)

# Inline reset: "(resets HH:MM on DD Mon)" etc.
_RESET_INLINE_RE = re.compile(r"\(resets?\s+(.+?)\)", re.IGNORECASE)

# Legacy reset line on its own: "Resets ..."
_RESETS_LINE_RE = re.compile(r"Resets?\s+(.+)", re.IGNORECASE)

_DASH_RE = re.compile(r"[—\-]{1,3}")

# Progress-bar / box-drawing chrome lines to skip during label lookback.
_BAR_RE = re.compile(r"^[\s│╭╮╰╯─┌┐└┘├┤┬┴┼█░▓▒■□▪▫|]+$")

# Model sub-section header, e.g. "GPT-5.3-Codex-Spark limit:"
_MODEL_HEADER_RE = re.compile(r"^(.+?)\s+limit:\s*$", re.IGNORECASE)

# Box-drawing borders wrapping every line in codex-cli >=0.142 /status output,
# e.g. "│  5h limit:  [bar] 78% left  │". Stripped before parsing so the trailing
# border doesn't defeat model-header / reset matching (which anchor on end-of-line).
_LEFT_BORDER_RE = re.compile(r"^\s*[│|]\s?")
_RIGHT_BORDER_RE = re.compile(r"\s*[│|]\s*$")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _strip_border(line: str) -> str:
    line = _LEFT_BORDER_RE.sub("", line)
    line = _RIGHT_BORDER_RE.sub("", line)
    return line


def _slugify_model(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def _classify_label(label: str, model_section: str | None = None) -> str | None:
    """Return the canonical key for a label line, or None."""
    for key in ("code-review-week", "5h", "week"):
        for fragment in FIELD_KEYS[key]:
            if fragment in label:
                if key == "week" and (
                    "code review" in label.lower() or "5" in label
                ):
                    continue
                if model_section:
                    return f"{key}-{_slugify_model(model_section)}"
                return key
    return None


def _parse_status(text: str) -> list[QuotaWindow] | None:
    """Parse Codex /status output.  Returns None if status looks unloaded."""
    text = _strip_ansi(text)
    lines = [_strip_border(line) for line in text.splitlines()]
    windows: list[QuotaWindow] = []

    pct_matches = list(_PCT_RE.finditer("\n".join(lines)))
    if not pct_matches:
        for line in lines:
            stripped = line.strip()
            if stripped and _DASH_RE.fullmatch(stripped):
                return None
        return None

    model_section: str | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Detect model sub-section header (no percentage on the line).
        mh = _MODEL_HEADER_RE.match(stripped)
        if mh and not _PCT_RE.search(stripped):
            model_section = mh.group(1).strip()
            i += 1
            continue

        pct_match = _PCT_RE.search(line)
        if pct_match:
            pct_value = int(pct_match.group(1))
            mode = pct_match.group(2).lower()
            percent_used = (100 - pct_value) if mode == "left" else pct_value

            # Try inline label: text before '[' on the same line.
            label_line = ""
            bracket_pos = line.find("[")
            if bracket_pos > 0:
                candidate = line[:bracket_pos].strip()
                candidate = re.sub(r"^[│|]\s*", "", candidate)
                candidate = re.sub(r"\s*:?\s*$", "", candidate).strip()
                if candidate:
                    label_line = candidate

            # Fall back to lookback (old box-drawing format).
            if not label_line:
                for back in range(i - 1, max(i - 5, -1), -1):
                    s = lines[back].strip()
                    if not s:
                        continue
                    if _PCT_RE.search(s):
                        continue
                    if _BAR_RE.match(s):
                        continue
                    inner = re.sub(r"^[│|]\s*", "", s)
                    inner = re.sub(r"\s*[│|]$", "", inner).strip()
                    if inner:
                        label_line = inner
                        break

            key = _classify_label(label_line, model_section)
            if key is None:
                log.warning("codex: could not classify label %r, skipping", label_line)
                i += 1
                continue

            # Try inline reset: "(resets ...)" on the same line.
            resets_at: datetime | None = None
            rm = _RESET_INLINE_RE.search(line)
            if rm:
                resets_at = _try_parse_reset(rm.group(1).strip())
            else:
                # Fall back to forward scan (old format).
                for fwd in range(i + 1, min(i + 4, len(lines))):
                    rm2 = _RESETS_LINE_RE.search(lines[fwd])
                    if rm2:
                        resets_at = _try_parse_reset(rm2.group(1).strip())
                        break

            raw_block = "\n".join(lines[max(0, i - 2) : min(len(lines), i + 3)])
            windows.append(
                QuotaWindow(
                    key=key,
                    label=label_line,
                    percent_used=percent_used,
                    resets_at=resets_at,
                    raw_text=raw_block,
                )
            )
        i += 1

    return windows


def _try_parse_reset(text: str) -> datetime | None:
    text = text.strip()

    # Time-only "HH:MM" (5h window) — no date given, so resolve to the next
    # occurrence of that wall-clock time.
    m_time = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if m_time:
        now = datetime.now()
        reset = now.replace(
            hour=int(m_time.group(1)),
            minute=int(m_time.group(2)),
            second=0,
            microsecond=0,
        )
        if reset <= now:
            reset += timedelta(days=1)
        return reset

    # "HH:MM on DD Mon" — e.g. "04:13 on 19 May"
    m = re.match(r"(\d{1,2}:\d{2})\s+on\s+(\d{1,2})\s+(\w+)", text)
    if m:
        time_str, day, month = m.group(1), m.group(2), m.group(3)
        year = datetime.now().year
        for fmt in ("%Y %d %B %H:%M", "%Y %d %b %H:%M"):
            try:
                return datetime.strptime(f"{year} {day} {month} {time_str}", fmt)
            except ValueError:
                continue

    # Relative "in Xh Ym" — no absolute time available.
    if text.lower().startswith("in "):
        return None

    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d", "%b %d, %Y", "%b %d %Y"):
        try:
            return datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
    m2 = re.search(r"\d{4}-\d{2}-\d{2}", text)
    if m2:
        try:
            return datetime.strptime(m2.group(0), "%Y-%m-%d")
        except ValueError:
            pass
    return None


class CodexProvider:
    name = "codex"

    def __init__(self, accounts_config: list[AccountConfig]) -> None:
        self._accounts_config = accounts_config

    def accounts(self) -> list[Account]:
        return [
            Account(name=ac.name, env=ac.env, extra=ac.extra)
            for ac in self._accounts_config
        ]

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult:
        log.info("codex: scraping account=%s", account.name)
        try:
            return self._scrape_inner(account, timeout)
        except TmuxTimeout as exc:
            log.error("codex: tmux timeout account=%s err=%s", account.name, exc)
            return ScrapeErr(f"timeout: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("codex: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

    def _scrape_inner(self, account: Account, timeout: int) -> ScrapeResult:
        with tmux_session("codex", env=account.env) as sess:
            # 1. Wait for input prompt or trust prompt.
            log.debug("codex: waiting for initial prompt")
            capture = sess.wait_for(r"[>❯›]|trust|Yes, continue", timeout=timeout)

            # 2. If trust prompt, press Enter to accept.
            if "trust" in capture.lower() or "Yes, continue" in capture:
                log.info("codex: trust prompt detected, accepting")
                sess.send_key("Enter")
                sess.wait_for(r"[>❯›]", timeout=timeout)

            # 3. Send /status and submit.  Codex's slash-command autocomplete
            #    pops up on "/" and swallows the first Enter (it accepts the
            #    highlighted completion into the composer instead of submitting),
            #    so submitting needs a second Enter.  We retry Enter until the
            #    status panel renders rather than assuming a fixed key count,
            #    which keeps working across codex-cli TUI tweaks.
            log.debug("codex: sending /status")
            sess.send_text("/status")
            time.sleep(1.0)  # let the autocomplete popup settle

            panel_re = r"requests|usage|limit|%\s*(?:used|left)"
            final_capture: str | None = None
            for attempt in range(4):
                sess.send_key("Enter")
                try:
                    final_capture = sess.wait_for(
                        panel_re, timeout=min(timeout, 8)
                    )
                    break
                except TmuxTimeout:
                    log.info(
                        "codex: status panel not up after Enter #%d, retrying",
                        attempt + 1,
                    )

            if final_capture is None:
                log.warning("codex: status panel never appeared")
                return ScrapeErr("codex-status-not-loaded")

            log.debug("codex: captured %d chars", len(final_capture))

            # The panel frame renders immediately but the limit values load
            # asynchronously (dashes first) — re-capture until they populate
            # instead of failing on the first dash-only snapshot.
            windows = _parse_status(final_capture)
            values_deadline = time.monotonic() + min(timeout, 15)
            while windows is None and time.monotonic() < values_deadline:
                time.sleep(1.0)
                final_capture = sess.capture()
                windows = _parse_status(final_capture)

            if windows is None:
                log.warning("codex: status not loaded (dashes or empty)")
                return ScrapeErr("codex-status-not-loaded")

            if not windows:
                log.warning("codex: no quota windows parsed from capture")
                return ScrapeErr("parse-empty")

            log.info(
                "codex: scraped %d windows account=%s keys=%s",
                len(windows),
                account.name,
                [w.key for w in windows],
            )
            return ScrapeOk(windows)
