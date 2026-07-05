"""Claude Code provider -- OAuth usage API primary, tmux /usage scrape fallback.

Source chain (see ai_quota.sources for the degraded/re-probe logic):

1. ``GET https://api.anthropic.com/api/oauth/usage`` -- read-only usage
   endpoint (consumes no quota) authenticated with the Bearer token that
   Claude Code itself maintains in ``.credentials.json``. We never refresh
   the token ourselves; if it is expired the API path is skipped until a
   running Claude Code session refreshes it. Poll floor: >= 180 s (enforced
   globally by the scheduler's MIN_SCRAPE_INTERVAL_SEC = 240 s).
2. tmux scrape of the /usage panel (previous primary, now fallback).

Security: the access token must NEVER be logged, printed, or embedded in
error messages. All SourceError messages below are constructed from status
codes / field names only.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from ai_quota.config import AccountConfig
from ai_quota.providers.base import (
    Account,
    QuotaWindow,
    ScrapeErr,
    ScrapeOk,
    ScrapeResult,
)
from ai_quota.sources import SourceError, SourceHealth, SourceUnavailable
from ai_quota.tmux import TmuxTimeout, tmux_session

log = logging.getLogger(__name__)

OAUTH_USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
_OAUTH_BETA = "oauth-2025-04-20"
# Without a claude-code User-Agent the endpoint starts throttling with 429s.
_USER_AGENT = "claude-code/2.1.0"
API_TIMEOUT_SEC = 15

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
# "4pm", "4:30pm", "9 pm" -> 12h clock with am/pm.
_CLOCK_RE = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*([ap]m)$", re.IGNORECASE)
# "Jul 1, 4pm" / "July 1 4:30pm" -> month name, day, clock (no year).
_MONTH_DAY_TIME_RE = re.compile(r"^([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(.+)$")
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
    raw = _TZ_PAREN_RE.sub("", text).strip()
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

    # 2. "Jul 1, 4pm" -- month + day + clock, no year. Infer the nearest year.
    md = _MONTH_DAY_TIME_RE.match(raw)
    if md:
        clock = _parse_clock(md.group(3))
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
                    dt = datetime(now.year, month, int(md.group(2)), clock[0], clock[1])
                except ValueError:
                    return None
                # Year boundary: a date well in the past means next year's reset.
                if dt < now - timedelta(days=1):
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


# ------------------------------------------------------------------
# API primary source
# ------------------------------------------------------------------


def _credentials_path(account: Account) -> Path:
    """Credentials file of the account's Claude config dir (default ~/.claude)."""
    config_dir = account.env.get("CLAUDE_CONFIG_DIR") or "~/.claude"
    return Path(config_dir).expanduser() / ".credentials.json"


def _load_access_token(path: Path, *, now_ms: int | None = None) -> str:
    """Read the OAuth access token maintained by Claude Code.

    Raises SourceUnavailable (soft skip, no degraded-count) if the file or
    fields are missing or the token is expired -- Claude Code refreshes the
    8h token itself; we never do (V1 rule).
    """
    try:
        with open(path) as f:
            creds = json.load(f)
    except FileNotFoundError:
        raise SourceUnavailable("credentials file missing") from None
    except (json.JSONDecodeError, OSError):
        raise SourceUnavailable("credentials file unreadable") from None

    oauth = creds.get("claudeAiOauth") or {}
    token = oauth.get("accessToken")
    expires_at = oauth.get("expiresAt")
    if not token:
        raise SourceUnavailable("no access token in credentials")
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    if isinstance(expires_at, (int, float)) and expires_at <= now_ms:
        raise SourceUnavailable("access token expired")
    return str(token)


def _fetch_api_usage(token: str, timeout: int = API_TIMEOUT_SEC) -> dict:
    """GET the OAuth usage endpoint. Raises SourceError on any failure.

    Error messages deliberately contain only status codes / exception class
    names -- never the token or any header contents.
    """
    req = urllib.request.Request(
        OAUTH_USAGE_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "anthropic-beta": _OAUTH_BETA,
            "User-Agent": _USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise SourceError(f"http-{resp.status}")
            body = resp.read()
    except urllib.error.HTTPError as exc:
        raise SourceError(f"http-{exc.code}") from None
    except urllib.error.URLError as exc:
        reason = type(exc.reason).__name__ if exc.reason is not None else "unknown"
        raise SourceError(f"network-error ({reason})") from None
    except TimeoutError:
        raise SourceError(f"timeout after {timeout}s") from None

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise SourceError("invalid json body") from None
    if not isinstance(data, dict):
        raise SourceError("unexpected json shape")
    return data


def _iso_to_local_naive(iso: str | None) -> datetime | None:
    """Convert an API ISO timestamp (usually UTC) to naive local time.

    state.json historically stores naive local datetimes (the scrape parser
    produces them), so all consumers expect that format.
    """
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt.replace(microsecond=0)


def parse_api_usage(data: dict) -> list[QuotaWindow]:
    """Map the OAuth usage response onto the scrape-compatible window keys.

    five_hour -> "session", seven_day -> "week" (same keys and labels the
    tmux scrape path produces, so every consumer keeps working unchanged).
    Per-model scoped limits (limits[] kind=weekly_scoped) are dropped, in
    parity with the scrape parser's per-model-week guard.
    """
    five = data.get("five_hour") or {}
    if five.get("utilization") is None:
        raise SourceError("missing five_hour.utilization")

    windows = [
        QuotaWindow(
            key="session",
            label="Current session",
            percent_used=int(round(float(five["utilization"]))),
            resets_at=_iso_to_local_naive(five.get("resets_at")),
            raw_text="api:five_hour",
        )
    ]

    seven = data.get("seven_day") or {}
    if seven.get("utilization") is not None:
        windows.append(
            QuotaWindow(
                key="week",
                label="Current week (all models)",
                percent_used=int(round(float(seven["utilization"]))),
                resets_at=_iso_to_local_naive(seven.get("resets_at")),
                raw_text="api:seven_day",
            )
        )
    return windows


class ClaudeProvider:
    name = "claude"

    def __init__(
        self,
        accounts_config: list[AccountConfig],
        health: SourceHealth | None = None,
    ) -> None:
        self._accounts_config = accounts_config
        self._health = health or SourceHealth()

    def accounts(self) -> list[Account]:
        return [Account(name=ac.name, env=ac.env, extra=ac.extra) for ac in self._accounts_config]

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult:
        started = time.monotonic()

        # 1. API primary source.
        api_result = self._try_api(account)
        if api_result is not None:
            return api_result

        # 2. tmux scrape fallback (with the remaining time budget).
        remaining = max(30, int(timeout - (time.monotonic() - started)))
        log.info("claude: scraping account=%s (fallback)", account.name)
        try:
            return self._scrape_inner(account, remaining)
        except TmuxTimeout as exc:
            log.error("claude: tmux timeout account=%s err=%s", account.name, exc)
            return ScrapeErr(f"timeout: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("claude: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

    def _try_api(self, account: Account) -> ScrapeOk | None:
        """Attempt the OAuth usage API. Returns None to fall through to scrape."""
        if not self._health.should_try_api(self.name, account.name):
            log.debug("claude: api degraded, skipping until re-probe")
            return None

        try:
            token = _load_access_token(_credentials_path(account))
        except SourceUnavailable as exc:
            log.info("claude: api unavailable (%s) — using scrape fallback", exc)
            return None

        try:
            data = _fetch_api_usage(token)
            windows = parse_api_usage(data)
        except SourceError as exc:
            self._health.record_api_failure(self.name, account.name)
            log.warning("claude: api fetch failed (%s) — using scrape fallback", exc)
            return None
        except Exception as exc:  # noqa: BLE001
            self._health.record_api_failure(self.name, account.name)
            # Log the exception class only: a full trace could embed request
            # objects carrying the Authorization header.
            log.warning(
                "claude: unexpected api error (%s) — using scrape fallback",
                type(exc).__name__,
            )
            return None

        self._health.record_api_success(self.name, account.name)
        log.info(
            "claude: usage via api account=%s keys=%s",
            account.name,
            [w.key for w in windows],
        )
        return ScrapeOk(windows, source="api")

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
