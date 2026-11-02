"""Codex CLI provider -- local rollout-JSONL primary, tmux /status scrape fallback.

Every codex session appends ``rate_limits`` events to
``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-*.jsonl`` — a purely local file, no
network involved. Per 15-min daemon cycle :func:`decide_source` picks one of:

1. **jsonl** — newest rollout ``rate_limits`` line is < 14 min old: use it,
   no tmux launch. (codex >= 0.16x keeps sessions in sqlite and the rollout files
   no longer carry ``rate_limits``, so in practice this rarely fires.)
2. **scrape (post-reset)** — a known 5h/week ``resets_at`` lies in the past,
   now >= resets_at + 30 min, and no data (jsonl or scrape) newer than that
   reset exists: one tmux scrape so the display shows the real post-reset
   values (the account is shared with a colleague).
3. **scrape (idle)** — jsonl data is >= 14 min old and the last tmux scrape is
   >= 14 min ago: scrape (effectively once per 15-min cycle).
4. **skip** — otherwise do nothing; the last values stay and the cycle is NOT
   counted as a failure. Exception: if the STORED data is implausible (nothing
   stored, or a window without reset time) a re-scrape is allowed after 10 min.

An explicit ``ai-quota refresh`` calls ``scrape(force=True)``: no decision, always
a real tmux scrape (the skip rule must never block it).

A tmux scrape is only stored if every parsed window has a percentage in 0..100
AND a reset time (see :func:`validate_scraped_windows`); otherwise it is a failed
scrape and the last good value stays. A half-parsed row used to be stored as
"0 %, no reset".

The Spark sublimits (``5h-gpt-5-3-codex-spark`` / ``week-...``) only exist in
the /status scrape. JSONL results therefore MERGE into state.json instead of
replacing it (see storage.apply_result_to_state) so those keys survive.

The time of the last real tmux scrape is persisted in a marker file in the
state dir (state.json's ``last_scrape`` is bumped by jsonl updates too, so it
can no longer serve that purpose).
"""
from __future__ import annotations

import json
import logging
import os
import re
import stat
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ai_quota.config import DEFAULT_STATE_DIR, DEFAULT_STATE_JSON, AccountConfig
from ai_quota.providers.base import (
    Account,
    QuotaWindow,
    ScrapeErr,
    ScrapeOk,
    ScrapeResult,
    ScrapeSkip,
    validate_scraped_windows,
)
from ai_quota.startup import (
    UPDATE_PROMPT_RE,
    clear_startup_prompts,
    find_blocking_menu,
    strip_ansi,
)
from ai_quota.startup import wait_plain as _wait_plain
from ai_quota.tmux import TmuxError, TmuxTimeout, tmux_session

log = logging.getLogger(__name__)

# Decision thresholds (see module docstring / decide_source).
# Just under the 15-min daemon interval: the account is shared, and a colleague's usage
# never shows up in the local jsonl, so only a /status scrape every cycle stays current.
JSONL_FRESH_SEC = 14 * 60
TMUX_IDLE_SEC = 14 * 60
POST_RESET_GRACE_SEC = 30 * 60
IMPLAUSIBLE_RETRY_SEC = 10 * 60
ROLLOUT_MAX_FILES = 5
# The update check pops its menu asynchronously, often only after "/status" is typed; with it on,
# every scrape of codex >= 0.163 ended in "status panel never appeared". Off for the scrape only.
CODEX_COMMAND = "codex -c check_for_update_on_startup=false"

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

# Progress-bar / box-drawing chrome lines to skip during label lookback.
_BAR_RE = re.compile(r"^[\s│╭╮╰╯─┌┐└┘├┤┬┴┼█░▓▒■□▪▫|]+$")

# Model sub-section header, e.g. "GPT-5.3-Codex-Spark limit:"
_MODEL_HEADER_RE = re.compile(r"^(.+?)\s+limit:\s*$", re.IGNORECASE)

# "Ist das /status-Panel oben?" — bewusst NUR das Label einer Limit-Zeile ("5h limit:",
# "Weekly limit:", "<Modell> limit:"). Frueher stand hier `requests|usage|limit|%\s*(?:used|left)`,
# und jedes dieser lockeren Alternativen matcht in codex-cli 0.154 etwas, das VOR dem Panel da ist:
#   • das Slash-Autocomplete, das schon auf "/" aufgeht:
#       "/status      show current session configuration and token usage"   → `usage`
#   • die Status-Zeile am unteren Rand (wenn [tui].status_line ein Limit zeigt):
#       "gpt-5.6-sol high · Context 0% used · weekly 100% left"             → `%\s*left`
#   • die Panel-Kopfzeile "information on rate limits and credits"          → `limit`
# wait_for() kehrte damit sofort zurueck, die Enter-Retry-Schleife brach nach dem ERSTEN Enter ab
# — und genau den schluckt das Autocomplete (siehe Kommentar in _scrape_inner). Ergebnis: das Panel
# ging nie auf, der Scrape starb mit "codex-status-not-loaded" und der letzte Wert fror ein.
# Der Doppelpunkt ist der Diskriminator: weder Popup noch Status-Zeile noch Kopfzeile haben ihn.
# Er steht am Panel-RAHMEN, der vor den Werten rendert — die asynchron nachladenden Zahlen holt
# danach weiterhin die Werte-Schleife in _scrape_inner ab.
# (?i) steht INLINE im Muster, nicht als re-Flag: Session.wait_for() bekommt nur den
# Pattern-String und rekompiliert ihn selbst (mit re.DOTALL) — ein Flag am compile()-Aufruf
# waere auf dem Weg verloren gegangen.
_PANEL_READY_RE = re.compile(r"(?i)\blimit:")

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


# Human-facing window-type names for display labels (rendered as "model · window").
_WINDOW_DISPLAY: dict[str, str] = {
    "5h": "5h",
    "week": "Weekly",
    "code-review-week": "Code review weekly",
}


def _display_label(window_type: str, model_section: str | None) -> str:
    """Build a "<model> · <window>" display label.

    Codex' bare 5h/week windows are the account-wide plan limits across every
    model, so they read "<window> · all models"; per-model sublimits (e.g. the
    Spark windows) get the model name prefixed. This mirrors how the key encodes
    the model (see _classify_label) so no display surface shows two identically
    labelled rows.
    """
    base = _WINDOW_DISPLAY.get(window_type, window_type)
    if model_section:
        return f"{model_section} · {base}"
    return f"{base} · all models"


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


def _is_limit_line(line: str) -> bool:
    """True if *line* is a /status limit row ("<label> limit: [bar] N% left (resets ...)").

    A percentage alone proves nothing: codex' bottom status line ("<model> . Context 0% used .
    weekly 100% left") and the composer area carry percentages that are NOT panel rows. A real
    panel row has a progress bar or spells "limit". Everything else is chrome and must never be
    turned into a window (it would be stored as a bogus 0 % with no reset time).
    """
    if not _PCT_RE.search(line):
        return False
    return "[" in line or re.search(r"\blimit\b", line, re.IGNORECASE) is not None


def _parse_status(text: str, now: datetime | None = None) -> list[QuotaWindow] | None:
    """Parse Codex /status output.  Returns None if status looks unloaded (no limit rows yet)."""
    text = _strip_ansi(text)
    lines = [_strip_border(line) for line in text.splitlines()]
    windows: list[QuotaWindow] = []

    if not any(_is_limit_line(line) for line in lines):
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

        pct_match = _PCT_RE.search(line) if _is_limit_line(line) else None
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
            # Canonical window type (model stripped) for a consistent display label.
            base_key = _classify_label(label_line, None) or key
            window_label = _display_label(base_key, model_section)

            # Try inline reset: "(resets ...)" on the same line.
            resets_at: datetime | None = None
            rm = _RESET_INLINE_RE.search(line)
            if rm:
                resets_at = _try_parse_reset(rm.group(1).strip(), now)
            else:
                # Fall back to forward scan (old format).
                for fwd in range(i + 1, min(i + 4, len(lines))):
                    rm2 = _RESETS_LINE_RE.search(lines[fwd])
                    if rm2:
                        resets_at = _try_parse_reset(rm2.group(1).strip(), now)
                        break

            raw_block = "\n".join(lines[max(0, i - 2) : min(len(lines), i + 3)])
            windows.append(
                QuotaWindow(
                    key=key,
                    label=window_label,
                    percent_used=percent_used,
                    resets_at=resets_at,
                    raw_text=raw_block,
                )
            )
        i += 1

    return windows


_MONTHS = {
    name: i
    for i, name in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}

# "HH:MM" (24h, codex <= 0.154) or "H:MM AM/PM" (12h, codex-cli 0.162: "12:46 AM", "11:46 PM").
_CLOCK = r"(\d{1,2}):(\d{2})(?:\s*([AaPp])\.?[Mm]\.?)?"
_CLOCK_ONLY_RE = re.compile(_CLOCK)
_CLOCK_DAY_MONTH_RE = re.compile(_CLOCK + r"\s+on\s+(\d{1,2})\s+([A-Za-z]+)")
_CLOCK_MONTH_DAY_RE = re.compile(_CLOCK + r"\s+on\s+([A-Za-z]+)\s+(\d{1,2})")


def _clock(hour_s: str, minute_s: str, ampm: str | None) -> tuple[int, int] | None:
    hour, minute = int(hour_s), int(minute_s)
    if ampm:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if ampm.lower() == "p" else 0)
    if hour > 23 or minute > 59:
        return None
    return hour, minute


def _dated(
    clock: tuple[int, int], day: int, month_name: str, now: datetime
) -> datetime | None:
    month = _MONTHS.get(month_name[:3].lower())
    if month is None:
        return None
    try:
        reset = datetime(now.year, month, day, clock[0], clock[1])
    except ValueError:
        return None
    # The panel prints no year. A reset "on 2 Jan" read in late December belongs to next year.
    if reset < now - timedelta(days=180):
        try:
            reset = reset.replace(year=reset.year + 1)
        except ValueError:
            return None
    return reset


def _try_parse_reset(text: str, now: datetime | None = None) -> datetime | None:
    text = text.strip()
    now = now or datetime.now()

    # Time-only (5h window: "23:55" / "11:46 PM") — no date given, so resolve to the next
    # occurrence of that wall-clock time.
    m_time = _CLOCK_ONLY_RE.fullmatch(text)
    if m_time:
        clock = _clock(*m_time.groups())
        if clock is None:
            return None
        reset = now.replace(hour=clock[0], minute=clock[1], second=0, microsecond=0)
        if reset <= now:
            reset += timedelta(days=1)
        return reset

    # "HH:MM on DD Mon" / "H:MM AM on DD Mon" — e.g. "04:13 on 19 May", "12:46 AM on 18 Oct".
    m = _CLOCK_DAY_MONTH_RE.match(text)
    if m:
        clock = _clock(*m.groups()[:3])
        if clock is not None:
            return _dated(clock, int(m.group(4)), m.group(5), now)
        return None
    m = _CLOCK_MONTH_DAY_RE.match(text)
    if m:
        clock = _clock(*m.groups()[:3])
        if clock is not None:
            return _dated(clock, int(m.group(5)), m.group(4), now)
        return None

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


# ------------------------------------------------------------------
# Primary source: rate_limits lines from rollout-*.jsonl session files
# ------------------------------------------------------------------


def _unix_to_local_naive(ts: Any) -> datetime | None:
    """Unix timestamp -> naive local datetime (state.json's historic format)."""
    if not isinstance(ts, (int, float)) or ts <= 0:
        return None
    try:
        return datetime.fromtimestamp(ts)
    except (OverflowError, OSError, ValueError):
        return None


def _unix_to_utc(ts: Any) -> datetime | None:
    if not isinstance(ts, (int, float)) or ts <= 0:
        return None
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


# Codex' rate_limits payload is POSITIONAL (primary/secondary), but which real window sits in
# which slot depends on the account: a Pro account sends primary=5h + secondary=weekly, while the
# account seen on 2026-09-07 sends primary=WEEKLY (window_minutes 10080) and secondary=null.
# Trusting the position silently files a weekly value under "5h", which leaves windows["week"]
# empty — and agentsuite's codex_quota() reads exactly that key, so its park/bounded gate goes
# blind (missing data is deliberately read as "warn + launch"). Classify by the declared window
# length instead, and only fall back to the positional guess when the field is absent.
_WEEK_MIN_MINUTES = 1440  # >= a day of window is a "weekly"-class limit, not a session limit


def _window_key(window_minutes: Any, fallback: str) -> str:
    try:
        minutes = int(window_minutes)
    except (TypeError, ValueError):
        return fallback
    return "week" if minutes >= _WEEK_MIN_MINUTES else "5h"


def parse_session_rate_limits(
    rate_limits: dict[str, Any], *, now: datetime | None = None
) -> list[QuotaWindow]:
    """Map a rollout-file rate_limits payload (snake_case) onto 5h/week windows.

    The sample is as old as the last codex session activity. If a window's
    resets_at already lies in the past, the window has reset since the sample
    was written: report 0 % with no reset time and mark it derived (raw_text).
    """
    now = now or datetime.now()
    prim = rate_limits.get("primary") or {}
    if prim.get("used_percent") is None:
        raise ValueError("missing rate_limits.primary.used_percent")

    sec = rate_limits.get("secondary") or {}
    windows: list[QuotaWindow] = []
    for part, fallback_key in ((prim, "5h"), (sec, "week")):
        pct_raw = part.get("used_percent")
        if pct_raw is None:
            continue
        key = _window_key(part.get("window_minutes"), fallback_key)
        label = _display_label(key, None)
        percent = int(round(float(pct_raw)))
        resets_at = _unix_to_local_naive(part.get("resets_at"))
        raw = f"jsonl:{key}"
        if resets_at is not None and resets_at <= now:
            percent = 0
            resets_at = None
            raw = f"jsonl:{key} derived-reset (window reset after last session sample)"
        windows.append(
            QuotaWindow(
                key=key,
                label=label,
                percent_used=percent,
                resets_at=resets_at,
                raw_text=raw,
            )
        )
    return windows


def _parse_line_timestamp(obj: dict[str, Any]) -> datetime | None:
    """Rollout-line 'timestamp' (ISO, usually ...Z) -> aware UTC datetime."""
    raw = obj.get("timestamp")
    if not isinstance(raw, str):
        return None
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def latest_rollout_rate_limits(
    sessions_dir: Path, max_files: int = ROLLOUT_MAX_FILES
) -> tuple[dict[str, Any], datetime] | None:
    """Last rate_limits payload from the newest rollout files (newest first).

    Returns (payload, sample_time_utc). The newest rollout can be a
    just-started session without a token_count line yet, so up to *max_files*
    newest files are checked before giving up.
    """
    if not sessions_dir.is_dir():
        return None
    try:
        files = sorted(
            sessions_dir.glob("*/*/*/rollout-*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None

    for path in files[:max_files]:
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if '"rate_limits"' not in line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            payload = obj.get("payload")
            rate_limits = payload.get("rate_limits") if isinstance(payload, dict) else None
            if not isinstance(rate_limits, dict):
                continue
            if (rate_limits.get("primary") or {}).get("used_percent") is None:
                continue
            ts = _parse_line_timestamp(obj)
            if ts is None:
                ts = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            return rate_limits, ts
    return None


# ------------------------------------------------------------------
# Per-cycle source decision (pure, injectable timestamps)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class SourceDecision:
    action: str  # "jsonl" | "scrape" | "skip"
    reason: str


def decide_source(
    *,
    now: datetime,
    jsonl_ts: datetime | None,
    last_tmux_at: datetime | None,
    known_resets: list[datetime],
    state_implausible: bool = False,
) -> SourceDecision:
    """Pick the data source for this cycle. All datetimes must be aware UTC.

    Rules (in order, operator-specified):
    1. jsonl sample < 14 min old       -> use jsonl, no tmux.
    2. a known resets_at is in the past, now >= resets_at + 30 min, and no
       data (jsonl or scrape) newer than that reset exists -> one tmux scrape.
    3. jsonl stale (>= 14 min / absent) AND last tmux scrape >= 14 min ago
       (or never)                      -> tmux scrape.
    4. otherwise                       -> skip (keep last values, no error) -- unless the
       STORED data is implausible (no windows, or a window without a reset time, e.g. left
       behind by a scrape that only half parsed): then re-scrape after IMPLAUSIBLE_RETRY_SEC
       instead of freezing the bad value for the rest of the hour.

    An explicit ``ai-quota refresh`` bypasses this function (CodexProvider.scrape(force=True)).
    """
    if jsonl_ts is not None and (now - jsonl_ts).total_seconds() < JSONL_FRESH_SEC:
        return SourceDecision("jsonl", "jsonl-fresh")

    data_times = [t for t in (jsonl_ts, last_tmux_at) if t is not None]
    latest_data = max(data_times) if data_times else None
    for reset in sorted(known_resets):
        if reset > now:
            continue
        if (now - reset).total_seconds() < POST_RESET_GRACE_SEC:
            continue
        if latest_data is not None and latest_data > reset:
            continue
        return SourceDecision("scrape", f"post-reset (resets_at={reset.isoformat()})")

    if last_tmux_at is None or (now - last_tmux_at).total_seconds() >= TMUX_IDLE_SEC:
        return SourceDecision("scrape", "idle-fallback (jsonl stale, tmux due)")

    if (
        state_implausible
        and last_tmux_at is not None
        and (now - last_tmux_at).total_seconds() >= IMPLAUSIBLE_RETRY_SEC
    ):
        return SourceDecision("scrape", "stored data implausible (retry)")

    return SourceDecision("skip", "jsonl stale but tmux scraped recently")


# ------------------------------------------------------------------
# tmux driving helpers (pure enough to test against a scripted fake session)
# ------------------------------------------------------------------

# The empty/active composer line ("› Ask Codex to do anything"); old versions print "> ".
# A selected menu row looks the same ("›"), so the shared startup code checks menus FIRST.
_COMPOSER_RE = re.compile(r"(?m)^\s*[›❯>](?:\s|$)")
_TRUST_RE = re.compile(r"trust|Yes, continue", re.IGNORECASE)

# The folder-trust prompt is never answered: Enter saves a permanent trust decision for the
# working directory (the daemon runs in $HOME), Escape means "Quit" and kills codex mid-scrape
# (2026-11, mectec: journal "menu appeared after /status, dismissing with Escape", then
# "tmux session ... is gone (exit 1)"). Trusting a folder is the operator's decision.
TRUST_REQUIRED = (
    "codex-trust-required: codex asks to trust the working directory for this account; "
    "ai-quota never answers that prompt (trust a scrape folder yourself, then retry)"
)
# The trust prompt's own question. Passed as menu_re, so a trust prompt WITHOUT numbered rows
# still counts as a blocking menu instead of a ready composer (which would get "/status" + Enter).
_TRUST_PROMPT_RE = re.compile(
    r"Trust this folder\?|Do you trust the (?:contents|files)", re.IGNORECASE
)


def _is_trust_menu(text: str, menu: str) -> bool:
    # An "Update available" text elsewhere on the screen is a banner; a menu whose own line is
    # the update row is an update menu, not a trust prompt.
    return bool(_TRUST_RE.search(text)) and UPDATE_PROMPT_RE.search(menu) is None


def _ready_composer(sess: Any, timeout: float) -> str | None:
    """Get codex to an idle composer. Returns None when ready, else a ScrapeErr reason.

    codex opens with a blocking prompt whenever something needs a decision: "trust this
    directory", but also "Update available -- 1. Update now (runs `npm install -g ...`)". The
    default-selected row is "Update now", and the first Enter pressed here used to ACCEPT it: codex
    ran the installer and exited, the tmux session vanished mid-scrape, and every scrape for days
    died with "capture-pane returned non-zero exit status 1" (a bare ">", "›" matched as 'ready'
    on the menu cursor itself). The trust prompt fails the scrape with TRUST_REQUIRED and gets no
    key at all; update and every other menu is dismissed with Escape ("esc skip") and never
    accepted. The loop lives in ai_quota.startup.
    """
    return clear_startup_prompts(
        sess,
        name="codex",
        timeout=timeout,
        composer_re=_COMPOSER_RE,
        trust_re=_TRUST_RE,
        menu_re=_TRUST_PROMPT_RE,
        accept_trust=lambda _s, _text: TRUST_REQUIRED,
    )


def check_workdir(path: str) -> str | None:
    """None if *path* is a safe per-account start folder for codex, else a ScrapeErr reason.

    The folder decides which project trust codex applies, so a wrong one must never silently
    fall back to the daemon's cwd: absolute, an existing directory owned by this user, not
    group/world-writable, no symlink anywhere in the path. ai-quota never creates it.
    """
    bad = "codex-workdir-invalid: " + path
    # realpath == path: absolute, normalised (no "..", ".", trailing "/") and no symlink.
    if os.path.realpath(path) != path:
        return bad + " (not absolute and normalised, or contains a symlink)"
    try:
        st = os.stat(path)
    except OSError:
        return bad + " (missing)"
    if not stat.S_ISDIR(st.st_mode):
        return bad + " (not a directory)"
    if st.st_uid != os.getuid() or st.st_mode & 0o022:
        return bad + " (wrong owner or group/world-writable)"
    return None


class CodexProvider:
    name = "codex"

    def __init__(
        self,
        accounts_config: list[AccountConfig],
        state_dir: Path | None = None,
        state_json_path: Path | None = None,
    ) -> None:
        self._accounts_config = accounts_config
        # Note: load_config never overrides these paths, so the defaults are
        # exactly what the daemon's Storage uses.
        self._state_dir = state_dir or DEFAULT_STATE_DIR
        self._state_json_path = state_json_path or DEFAULT_STATE_JSON

    def accounts(self) -> list[Account]:
        return [
            Account(name=ac.name, env=ac.env, extra=ac.extra)
            for ac in self._accounts_config
        ]

    # -- persistence helpers -------------------------------------------------

    def _tmux_marker_path(self, account_name: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", account_name)
        return self._state_dir / f"codex-last-tmux-scrape-{safe}"

    def _read_tmux_marker(self, account_name: str) -> datetime | None:
        try:
            raw = self._tmux_marker_path(account_name).read_text().strip()
            ts = datetime.fromisoformat(raw)
        except (OSError, ValueError):
            return None
        if ts.tzinfo is None:
            return None
        return ts.astimezone(timezone.utc)

    def _write_tmux_marker(self, account_name: str, when: datetime) -> None:
        try:
            self._state_dir.mkdir(parents=True, exist_ok=True)
            self._tmux_marker_path(account_name).write_text(when.isoformat())
        except OSError as exc:
            log.warning("codex: could not write tmux marker: %s", exc)

    def _state_windows(self, account_name: str) -> dict[str, Any]:
        try:
            with open(self._state_json_path) as f:
                state = json.load(f)
        except (OSError, ValueError):
            return {}
        windows = (
            state.get("providers", {})
            .get(self.name, {})
            .get("accounts", {})
            .get(account_name, {})
            .get("windows", {})
        )
        return windows if isinstance(windows, dict) else {}

    def _state_resets(self, account_name: str) -> list[datetime]:
        """Known 5h/week resets_at from state.json (naive local -> aware UTC)."""
        windows = self._state_windows(account_name)
        resets: list[datetime] = []
        for key in ("5h", "week"):
            raw = (windows.get(key) or {}).get("resets_at")
            if not raw:
                continue
            try:
                ts = datetime.fromisoformat(raw)
            except ValueError:
                continue
            if ts.tzinfo is None:
                ts = ts.astimezone()  # interpret naive as local time
            resets.append(ts.astimezone(timezone.utc))
        return resets

    def _state_implausible(self, account_name: str) -> bool:
        """Stored data that cannot be a real reading: nothing stored, a window with no reset
        time (a half-parsed scrape / derived value), or a percentage outside 0..100."""
        windows = self._state_windows(account_name)
        if not windows:
            return True
        for w in windows.values():
            if not isinstance(w, dict) or not w.get("resets_at"):
                return True
            pct = w.get("percent_used")
            if not isinstance(pct, (int, float)) or not 0 <= pct <= 100:
                return True
        return False

    def _codex_home(self, account: Account) -> Path:
        return Path(account.env.get("CODEX_HOME") or "~/.codex").expanduser()

    def _load_jsonl(self, account: Account) -> tuple[dict[str, Any], datetime] | None:
        try:
            return latest_rollout_rate_limits(self._codex_home(account) / "sessions")
        except Exception as exc:  # noqa: BLE001
            log.warning("codex: jsonl discovery failed (%s)", type(exc).__name__)
            return None

    # -- scrape entry point ----------------------------------------------------

    def scrape(
        self, account: Account, timeout: int = 90, *, force: bool = False
    ) -> ScrapeResult:
        """One reading. ``force=True`` (explicit ``ai-quota refresh``) skips the source decision
        and always does a real tmux scrape: the rollout files only know this machine's sessions,
        and the account is shared, so the operator asking for a refresh wants the server's number.
        """
        now = datetime.now(timezone.utc)
        jsonl = self._load_jsonl(account)
        jsonl_ts = jsonl[1] if jsonl else None
        last_tmux = self._read_tmux_marker(account.name)

        known_resets = self._state_resets(account.name)
        if jsonl:
            for part in ("primary", "secondary"):
                reset = _unix_to_utc((jsonl[0].get(part) or {}).get("resets_at"))
                if reset is not None:
                    known_resets.append(reset)

        if force:
            decision = SourceDecision("scrape", "forced refresh")
        else:
            decision = decide_source(
                now=now,
                jsonl_ts=jsonl_ts,
                last_tmux_at=last_tmux,
                known_resets=known_resets,
                state_implausible=self._state_implausible(account.name),
            )
        log.info(
            "codex: source decision account=%s action=%s (%s)",
            account.name,
            decision.action,
            decision.reason,
        )

        if decision.action == "jsonl":
            assert jsonl is not None
            try:
                windows = parse_session_rate_limits(jsonl[0], now=datetime.now())
            except ValueError as exc:
                # Malformed payload despite the discovery pre-check — fall
                # back to a real scrape rather than reporting nothing.
                log.warning("codex: jsonl payload unusable (%s), falling back", exc)
            else:
                log.info(
                    "codex: rate limits via rollout jsonl account=%s keys=%s",
                    account.name,
                    [w.key for w in windows],
                )
                return ScrapeOk(windows, source="jsonl", fetched_at=jsonl_ts)

        if decision.action == "skip":
            return ScrapeSkip(decision.reason)

        log.info("codex: scraping account=%s", account.name)
        try:
            result = self._scrape_inner(account, timeout)
        except TmuxTimeout as exc:
            log.error("codex: tmux timeout account=%s err=%s", account.name, exc)
            return ScrapeErr(f"timeout: {exc}")
        except TmuxError as exc:
            log.error("codex: tmux error account=%s err=%s", account.name, exc)
            return ScrapeErr(f"tmux: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("codex: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

        if isinstance(result, ScrapeOk):
            self._write_tmux_marker(account.name, datetime.now(timezone.utc))
        return result

    def _scrape_inner(self, account: Account, timeout: int) -> ScrapeResult:
        # Pin CODEX_HOME so the scraped account is the one the jsonl source reads, whatever the
        # invoking shell exports (an inherited CODEX_HOME otherwise silently picks another
        # account when `ai-quota refresh` is run from such a shell).
        env = {**account.env, "CODEX_HOME": str(self._codex_home(account))}
        # Optional per-account start folder (config `workdir`). Without one, codex starts in the
        # daemon's cwd as before; a configured but unsafe one fails the scrape, no fallback.
        workdir = account.extra.get("workdir")
        if workdir is not None:
            problem = check_workdir(workdir)
            if problem:
                log.warning("codex: account=%s %s", account.name, problem)
                return ScrapeErr(problem)
        with tmux_session(CODEX_COMMAND, env=env, cwd=workdir) as sess:
            # 1. Get past blocking startup prompts (trust: fail, no key; update/other: Escape).
            log.debug("codex: waiting for initial prompt")
            blocked = _ready_composer(sess, timeout)
            if blocked:
                log.warning("codex: %s", blocked)
                return ScrapeErr(blocked)

            # 2. Send /status and submit.  Codex's slash-command autocomplete
            #    pops up on "/" and swallows the first Enter (it accepts the
            #    highlighted completion into the composer instead of submitting),
            #    so submitting needs a second Enter.  We retry Enter until the
            #    status panel renders rather than assuming a fixed key count,
            #    which keeps working across codex-cli TUI tweaks.
            log.debug("codex: sending /status")
            sess.send_text("/status")
            time.sleep(1.0)  # let the autocomplete popup settle

            final_capture: str | None = None
            for attempt in range(4):
                # codex 0.162 pops the update menu asynchronously, AFTER the composer is up, so
                # it can land between typing /status and this Enter (whose pre-selected row is
                # "Update now"). Never Enter into a menu: dismiss it and retype /status. A late
                # trust prompt gets no key: Escape there means "Quit".
                text = strip_ansi(sess.capture())
                menu = find_blocking_menu(text, _TRUST_PROMPT_RE)
                if menu:
                    if _is_trust_menu(text, menu):
                        log.warning("codex: %s", TRUST_REQUIRED)
                        return ScrapeErr(TRUST_REQUIRED)
                    log.warning("codex: menu appeared after /status, dismissing with Escape")
                    sess.send_key("Escape")
                    time.sleep(1.0)
                    if find_blocking_menu(strip_ansi(sess.capture()), _TRUST_PROMPT_RE):
                        return ScrapeErr("codex-blocked-by-prompt: late menu")
                    sess.send_text("/status")
                    time.sleep(1.0)
                sess.send_key("Enter")
                try:
                    final_capture = _wait_plain(sess, _PANEL_READY_RE, min(timeout, 8))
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

            problem = validate_scraped_windows(windows)
            if problem:
                rows = [
                    next((ln.strip() for ln in w.raw_text.splitlines() if _is_limit_line(ln)), w.key)
                    for w in windows
                ]
                log.warning(
                    "codex: scrape rejected (%s), keeping last stored values; rows: %s",
                    problem,
                    rows,
                )
                return ScrapeErr(problem)

            log.info(
                "codex: scraped %d windows account=%s keys=%s",
                len(windows),
                account.name,
                [w.key for w in windows],
            )
            return ScrapeOk(windows)
