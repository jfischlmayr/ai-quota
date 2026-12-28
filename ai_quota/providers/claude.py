"""Claude Code provider -- scrapes /status Usage tab via tmux."""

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
from ai_quota.startup import (
    DIALOG_HINT_RE,
    clear_startup_prompts,
    select_and_confirm,
    trust_accept_selected,
)
from ai_quota.tmux import TmuxError, TmuxTimeout, tmux_session

log = logging.getLogger(__name__)

# Maps canonical key -> list of label fragments we look for (case-sensitive).
FIELD_KEYS: dict[str, list[str]] = {
    "session": ["Current session", "current session", "Session"],
    "week": ["Weekly Opus", "Weekly", "Week", "Current week (all", "Current week"],
    "week-sonnet": ["Weekly Sonnet", "Sonnet", "Sonnet only", "Current week (Sonnet"],
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def _is_per_model_week(label: str) -> bool:
    """True for a per-model weekly breakdown line like "Current week (Fable)".

    Claude's /usage now lists per-model weekly sub-limits (e.g. "(Fable)",
    "(Opus)") under "What's contributing to your limits usage?" alongside the
    aggregate "Current week (all models)" total. Only the aggregate is the
    canonical weekly window; per-model lines must not be classified as "week"
    (they would clobber the real value with a low per-model reading). The Sonnet
    breakdown has its own "week-sonnet" key and is handled before this.
    """
    lower = label.lower()
    return "current week (" in lower and "all" not in lower and "sonnet" not in lower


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
                # Guard: a per-model weekly breakdown ("Current week (Fable)") must
                # not clobber the aggregate "Current week (all models)" total.
                if key == "week" and _is_per_model_week(label):
                    continue
                return key
    return None


_PCT_RE = re.compile(r"(\d{1,3})%\s*used")
_RESETS_RE = re.compile(r"Resets?\s+(.+)", re.IGNORECASE)

# Progress-bar lines consist only of box-drawing, block chars, pipes, and whitespace.
_BAR_RE = re.compile(r"^[\s│╭╮╰╯─┌┐└┘├┤┬┴┼█░▓▒■□▪▫|]+$")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


# Startup screens (see ai_quota.startup for the rules): the folder-trust prompt is confirmed,
# every other menu is dismissed with Escape, nothing else ever gets an Enter.
#
# The trust prompt is a selectable menu, not a plain confirm. Claude Code >= 2.1.x pre-highlights
# "No, exit", so a bare Enter answers *no*: the CLI exits, tmux tears the session down, and every
# later send-keys dies with an opaque CalledProcessError instead of a readable scrape error. Move
# the cursor onto the accept option first, and only then press Enter.
_TRUST_ACCEPT_RE = re.compile(r"yes,\s*i\s*trust", re.IGNORECASE)
_TRUST_RE = re.compile(r"yes,\s*i\s*trust|quick safety check", re.IGNORECASE)
# The trust dialog has no numbered rows, so it is a blocking menu in its own right, next to the
# "Enter to confirm / Esc to dismiss" style footers other dialogs print.
_MENU_RE = re.compile(f"{_TRUST_RE.pattern}|{DIALOG_HINT_RE.pattern}", re.IGNORECASE)
# The composer prompt marker. Weak on purpose (a menu cursor looks the same): startup checks
# for blocking menus first, so this only decides "something is drawn".
_COMPOSER_RE = re.compile(r"[>❯]")
_TRUST_MAX_MOVES = 4
# Seconds the prompt marker needs before the input box accepts keys; the screen is re-checked
# for dialogs after this pause, right before "/usage" + Enter are sent.
_COMPOSER_SETTLE_SEC = 4.0


def _trust_accept_selected(capture: str) -> bool:
    """True if the trust menu cursor already sits on the "Yes, I trust" option."""
    return trust_accept_selected(capture, _TRUST_ACCEPT_RE)


def _accept_trust(sess: object, text: str) -> str | None:
    return select_and_confirm(
        sess,
        text,
        _TRUST_ACCEPT_RE,
        not_selectable="trust-accept-not-selectable",
        max_moves=_TRUST_MAX_MOVES,
    )


def _reset_optional(window: QuotaWindow) -> bool:
    """A window at 0 % used has not started, and Claude prints no "Resets" line for it (62 of
    3185 stored session readings were exactly that). Anything above 0 % is a running window and
    always has one: a missing reset there means the row was only partly parsed."""
    return window.percent_used == 0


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
                # Per-model weekly breakdown lines are expected and intentionally
                # dropped; only genuinely unknown labels warrant a warning.
                if _is_per_model_week(label_line):
                    log.debug("skipping per-model weekly breakdown %r", label_line)
                else:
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


# Trailing "(Europe/Vienna)" timezone annotation Claude appends to reset times.
_TZ_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")
# Claude appends elapsed time after the zone, e.g. "day 3 of 7" or "19m of 5h".
_PROGRESS_RE = re.compile(
    r"\s*[·•|-]\s*(?:day\s+\d+\s+of\s+\d+|(?:\d+h(?:\s*\d+m)?|\d+m)\s+of\s+5h)\s*$",
    re.IGNORECASE,
)
# "4pm", "4:30pm", "9 pm" -> 12h clock with am/pm.
_CLOCK_RE = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*([ap]m)$", re.IGNORECASE)
# "Jul 1, 4pm" / "July 1 4:30pm" -> month name, day, clock. Claude adds the year only when the
# reset falls into the next one: "Jan 3, 2027, 6am".
_MONTH_DAY_TIME_RE = re.compile(r"^([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(?:(\d{4}),?\s+)?(.+)$")
# "in ~3h" / "in 3 hours".
_REL_HOURS_RE = re.compile(r"^in\s+~?\s*(\d+)\s*h", re.IGNORECASE)


def _parse_clock(text: str) -> tuple[int, int] | None:
    """Parse a 12h clock like '4pm' or '4:30pm' into (hour24, minute)."""
    m = _CLOCK_RE.match(text.strip())
    if not m:
        return None
    hour = int(m.group(1)) % 12
    if m.group(3).lower() == "pm":
        hour += 12
    return hour, int(m.group(2) or 0)


def _try_parse_reset(text: str, *, now: datetime | None = None) -> datetime | None:
    """Best-effort parse of the reset time string.

    Handles Claude's current /usage formats -- "Jul 1, 4pm (Europe/Vienna)"
    (weekly) and "9pm (Europe/Vienna)" (session) -- as well as the older ISO
    formats and relative "in ~3h" hints. Returns a naive local datetime.
    """
    now = now or datetime.now()
    # Drop the trailing "(Timezone)" annotation; we store naive local times.
    raw = _TZ_PAREN_RE.sub("", _PROGRESS_RE.sub("", text.strip())).strip()
    if not raw:
        return None

    # 1. Explicit/ISO formats (back-compat with older Claude output).
    for fmt in (
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%b %d, %Y",
        "%b %d %Y",
    ):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue

    # 2. "Jul 1, 4pm" -- month + day + clock. Without a year, infer the nearest one.
    md = _MONTH_DAY_TIME_RE.match(raw)
    if md:
        clock = _parse_clock(md.group(4))
        if clock is not None:
            month = None
            for mon_fmt, token in (("%b", md.group(1)[:3]), ("%B", md.group(1))):
                try:
                    month = datetime.strptime(token, mon_fmt).month
                    break
                except ValueError:
                    continue
            if month is not None:
                try:
                    year = int(md.group(3) or now.year)
                    dt = datetime(year, month, int(md.group(2)), clock[0], clock[1])
                except ValueError:
                    return None
                # Year boundary: a date well in the past means next year's reset.
                if not md.group(3) and dt < now - timedelta(days=1):
                    dt = dt.replace(year=now.year + 1)
                return dt

    # 3. Time-only "9pm" -- today, or tomorrow if that time already passed.
    clock = _parse_clock(raw)
    if clock is not None:
        dt = now.replace(hour=clock[0], minute=clock[1], second=0, microsecond=0)
        if dt <= now:
            dt += timedelta(days=1)
        return dt

    # 4. Relative "in ~3h".
    rel = _REL_HOURS_RE.match(raw)
    if rel:
        return now + timedelta(hours=int(rel.group(1)))

    # 5. Last resort: an ISO date embedded anywhere in the text.
    m = re.search(r"\d{4}-\d{2}-\d{2}", raw)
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
        except TmuxError as exc:
            log.error("claude: tmux error account=%s err=%s", account.name, exc)
            return ScrapeErr(f"tmux: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("claude: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

    def _scrape_inner(self, account: Account, timeout: int) -> ScrapeResult:
        with tmux_session("claude", env=account.env) as sess:
            # 1. Get past blocking startup screens: trust prompt -> confirm, update/other
            #    menu -> Escape. Only then is the composer ready for "/usage" + Enter.
            log.debug("claude: waiting for initial prompt")
            blocked = clear_startup_prompts(
                sess,
                name="claude",
                timeout=timeout,
                composer_re=_COMPOSER_RE,
                trust_re=_TRUST_RE,
                accept_trust=_accept_trust,
                menu_re=_MENU_RE,
                settle=_COMPOSER_SETTLE_SEC,
            )
            if blocked:
                log.warning("claude: %s", blocked)
                return ScrapeErr(blocked)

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
            problem = validate_scraped_windows(windows, reset_optional=_reset_optional)
            if problem:
                log.warning(
                    "claude: scrape rejected (%s), keeping last stored values; rows: %s",
                    problem,
                    [(w.key, w.percent_used, w.resets_at is not None) for w in windows],
                )
                return ScrapeErr(problem)

            log.info(
                "claude: scraped %d windows account=%s keys=%s",
                len(windows),
                account.name,
                [w.key for w in windows],
            )
            return ScrapeOk(windows)
