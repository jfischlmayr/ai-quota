"""Codex CLI provider -- local rollout-JSONL primary, tmux /status scrape fallback.

Every codex session appends ``rate_limits`` events to
``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-*.jsonl`` — a purely local file, no
network involved. Per 15-min daemon cycle :func:`decide_source` picks one of:

1. **jsonl** — newest rollout ``rate_limits`` line is < 60 min old: use it,
   no tmux launch.
2. **scrape (post-reset)** — a known 5h/week ``resets_at`` lies in the past,
   now >= resets_at + 30 min, and no data (jsonl or scrape) newer than that
   reset exists: one tmux scrape so the display shows the real post-reset
   values (the account is shared with a colleague).
3. **scrape (idle)** — jsonl data is > 60 min old and the last tmux scrape is
   > 60 min ago: scrape (effectively max 1x/hour while codex is idle).
4. **skip** — otherwise do nothing; the last values stay and the cycle is NOT
   counted as a failure.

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
import re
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
)
from ai_quota.tmux import TmuxTimeout, tmux_session

log = logging.getLogger(__name__)

# Decision thresholds (see module docstring / decide_source).
JSONL_FRESH_SEC = 60 * 60
TMUX_IDLE_SEC = 60 * 60
POST_RESET_GRACE_SEC = 30 * 60
ROLLOUT_MAX_FILES = 5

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
            # Canonical window type (model stripped) for a consistent display label.
            base_key = _classify_label(label_line, None) or key
            window_label = _display_label(base_key, model_section)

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
                    label=window_label,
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
) -> SourceDecision:
    """Pick the data source for this cycle. All datetimes must be aware UTC.

    Rules (in order, operator-specified):
    1. jsonl sample < 60 min old       -> use jsonl, no tmux.
    2. a known resets_at is in the past, now >= resets_at + 30 min, and no
       data (jsonl or scrape) newer than that reset exists -> one tmux scrape.
    3. jsonl stale (>= 60 min / absent) AND last tmux scrape >= 60 min ago
       (or never)                      -> tmux scrape.
    4. otherwise                       -> skip (keep last values, no error).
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

    return SourceDecision("skip", "jsonl stale but tmux scraped recently")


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

    def _state_resets(self, account_name: str) -> list[datetime]:
        """Known 5h/week resets_at from state.json (naive local -> aware UTC)."""
        try:
            with open(self._state_json_path) as f:
                state = json.load(f)
        except (OSError, ValueError):
            return []
        windows = (
            state.get("providers", {})
            .get(self.name, {})
            .get("accounts", {})
            .get(account_name, {})
            .get("windows", {})
        )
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

    def _load_jsonl(self, account: Account) -> tuple[dict[str, Any], datetime] | None:
        codex_home = Path(account.env.get("CODEX_HOME") or "~/.codex").expanduser()
        try:
            return latest_rollout_rate_limits(codex_home / "sessions")
        except Exception as exc:  # noqa: BLE001
            log.warning("codex: jsonl discovery failed (%s)", type(exc).__name__)
            return None

    # -- scrape entry point ----------------------------------------------------

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult:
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

        decision = decide_source(
            now=now,
            jsonl_ts=jsonl_ts,
            last_tmux_at=last_tmux,
            known_resets=known_resets,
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
        except Exception as exc:  # noqa: BLE001
            log.exception("codex: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

        if isinstance(result, ScrapeOk):
            self._write_tmux_marker(account.name, datetime.now(timezone.utc))
        return result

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

            final_capture: str | None = None
            for attempt in range(4):
                sess.send_key("Enter")
                try:
                    final_capture = sess.wait_for(
                        _PANEL_READY_RE.pattern, timeout=min(timeout, 8)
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
