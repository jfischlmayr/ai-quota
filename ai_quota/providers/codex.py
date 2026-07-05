"""Codex CLI provider -- app-server API primary, JSONL + tmux scrape fallbacks.

Source chain (see ai_quota.sources for the degraded/re-probe logic):

1. ``codex app-server`` JSON-RPC (newline-delimited over stdio):
   initialize -> initialized -> account/rateLimits/read. No TUI, no quota
   consumed, answers in a few seconds. stdin must stay open until the
   response arrives (the server exits early otherwise).
2. Latest ``rate_limits`` line from the newest rollout-*.jsonl session file
   (written by every codex session). If its resets_at lies in the past the
   window is treated as reset (0 %) and marked derived in raw_text.
3. tmux scrape of /status (previous primary, now last resort).
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ai_quota import __version__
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

APP_SERVER_TIMEOUT_SEC = 20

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


# ------------------------------------------------------------------
# API primary source: `codex app-server` JSON-RPC
# ------------------------------------------------------------------


def _fetch_app_server_rate_limits(
    codex_bin: str,
    env: dict[str, str] | None = None,
    timeout: int = APP_SERVER_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run the initialize -> account/rateLimits/read exchange, return `result`.

    The exchange runs in a worker thread bounded by a wall-clock deadline
    (readline on a silent process would otherwise block forever). stdin is
    kept open for the whole exchange and only closed afterwards.
    """
    proc = subprocess.Popen(  # noqa: S603 -- fixed argv, no shell
        [codex_bin, "app-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )
    outcome: dict[str, Any] = {}

    def _send(obj: dict[str, Any]) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    def _exchange() -> None:
        try:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "clientInfo": {
                            "name": "ai-quota",
                            "title": "ai-quota",
                            "version": __version__,
                        }
                    },
                }
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("id") == 1:
                    if "error" in msg:
                        code = (msg.get("error") or {}).get("code")
                        outcome["error"] = f"initialize rpc-error code={code}"
                        return
                    _send({"jsonrpc": "2.0", "method": "initialized"})
                    _send({"jsonrpc": "2.0", "id": 2, "method": "account/rateLimits/read"})
                elif msg.get("id") == 2:
                    if "error" in msg:
                        code = (msg.get("error") or {}).get("code")
                        outcome["error"] = f"rateLimits rpc-error code={code}"
                    else:
                        outcome["result"] = msg.get("result")
                    return
            outcome.setdefault("error", "app-server closed stdout before responding")
        except BrokenPipeError:
            outcome.setdefault("error", "app-server pipe closed")
        except Exception as exc:  # noqa: BLE001
            outcome.setdefault("error", f"exchange failed ({type(exc).__name__})")

    worker = threading.Thread(target=_exchange, daemon=True)
    worker.start()
    worker.join(timeout)

    try:
        if proc.stdin is not None:
            proc.stdin.close()
    except OSError:
        pass
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()

    if worker.is_alive() or not outcome:
        raise SourceError(f"app-server timeout after {timeout}s")
    if "error" in outcome:
        raise SourceError(str(outcome["error"]))
    result = outcome.get("result")
    if not isinstance(result, dict):
        raise SourceError("app-server returned no result")
    return result


def _unix_to_local_naive(ts: Any) -> datetime | None:
    """Unix timestamp -> naive local datetime (state.json's historic format)."""
    if not isinstance(ts, (int, float)) or ts <= 0:
        return None
    try:
        return datetime.fromtimestamp(ts)
    except (OverflowError, OSError, ValueError):
        return None


def _windows_from_rate_limit(entry: dict[str, Any], suffix: str, origin: str) -> list[QuotaWindow]:
    """Map one {primary, secondary} rate-limit entry onto 5h/week windows."""
    windows: list[QuotaWindow] = []
    for part_name, key, label in (
        ("primary", "5h", "5h limit"),
        ("secondary", "week", "Weekly limit"),
    ):
        part = entry.get(part_name) or {}
        pct = part.get("usedPercent")
        if pct is None:
            continue
        windows.append(
            QuotaWindow(
                key=f"{key}{suffix}",
                label=label,
                percent_used=int(round(float(pct))),
                resets_at=_unix_to_local_naive(part.get("resetsAt")),
                raw_text=f"{origin}:{part_name}{suffix}",
            )
        )
    return windows


def parse_app_server_rate_limits(result: dict[str, Any]) -> list[QuotaWindow]:
    """Map account/rateLimits/read result onto the scrape-compatible keys.

    Base account limits -> "5h" / "week"; every extra entry in
    rateLimitsByLimitId (e.g. codex_bengalfox, limitName
    "GPT-5.3-Codex-Spark") -> "5h-<slug>" / "week-<slug>" — the same keys
    the tmux scrape path produces from the /status model sub-sections.
    """
    rate = result.get("rateLimits") or {}
    if (rate.get("primary") or {}).get("usedPercent") is None:
        raise SourceError("missing rateLimits.primary.usedPercent")

    windows = _windows_from_rate_limit(rate, "", "app-server")

    base_id = rate.get("limitId")
    by_id = result.get("rateLimitsByLimitId") or {}
    for limit_id in sorted(by_id):
        entry = by_id[limit_id]
        if not isinstance(entry, dict) or limit_id == base_id:
            continue
        name = entry.get("limitName") or limit_id
        windows.extend(
            _windows_from_rate_limit(entry, f"-{_slugify_model(str(name))}", "app-server")
        )
    return windows


# ------------------------------------------------------------------
# Fallback 1: latest rate_limits line from rollout-*.jsonl session files
# ------------------------------------------------------------------


def parse_session_rate_limits(
    rate_limits: dict[str, Any], *, now: datetime | None = None
) -> list[QuotaWindow]:
    """Map a session-file rate_limits payload (snake_case) onto 5h/week windows.

    The sample is as old as the last codex session activity. If a window's
    resets_at already lies in the past, the window has reset since the sample
    was written: report 0 % with no reset time and mark it derived.
    """
    now = now or datetime.now()
    prim = rate_limits.get("primary") or {}
    if prim.get("used_percent") is None:
        raise SourceError("missing rate_limits.primary.used_percent")

    windows: list[QuotaWindow] = []
    for part, key, label in (
        (prim, "5h", "5h limit"),
        (rate_limits.get("secondary") or {}, "week", "Weekly limit"),
    ):
        pct_raw = part.get("used_percent")
        if pct_raw is None:
            continue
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


def _latest_rollout_rate_limits(
    sessions_dir: Path, max_files: int = 5
) -> dict[str, Any] | None:
    """Last rate_limits payload from the newest rollout files (newest first).

    The newest rollout can be a just-started session without a token_count
    line yet, so up to *max_files* newest files are checked before giving up.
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
            payload = obj.get("payload") if isinstance(obj, dict) else None
            rate_limits = payload.get("rate_limits") if isinstance(payload, dict) else None
            if isinstance(rate_limits, dict):
                return rate_limits
    return None


class CodexProvider:
    name = "codex"

    def __init__(
        self,
        accounts_config: list[AccountConfig],
        health: SourceHealth | None = None,
    ) -> None:
        self._accounts_config = accounts_config
        self._health = health or SourceHealth()

    def accounts(self) -> list[Account]:
        return [
            Account(name=ac.name, env=ac.env, extra=ac.extra)
            for ac in self._accounts_config
        ]

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult:
        started = time.monotonic()

        # 1. API primary source (app-server JSON-RPC).
        result = self._try_api(account)
        if result is not None:
            return result

        # 2. Fallback 1: newest session-file rate_limits line.
        result = self._try_jsonl(account)
        if result is not None:
            return result

        # 3. Fallback 2: tmux scrape (with the remaining time budget).
        remaining = max(30, int(timeout - (time.monotonic() - started)))
        log.info("codex: scraping account=%s (fallback)", account.name)
        try:
            return self._scrape_inner(account, remaining)
        except TmuxTimeout as exc:
            log.error("codex: tmux timeout account=%s err=%s", account.name, exc)
            return ScrapeErr(f"timeout: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("codex: unexpected error account=%s", account.name)
            return ScrapeErr(f"error: {exc}")

    def _try_api(self, account: Account) -> ScrapeOk | None:
        """Attempt the app-server API. Returns None to fall through."""
        if not self._health.should_try_api(self.name, account.name):
            log.debug("codex: api degraded, skipping until re-probe")
            return None

        codex_bin = shutil.which("codex")
        if codex_bin is None:
            # Deterministic local condition — no degraded-count (parity with
            # SourceUnavailable semantics).
            log.info("codex: binary not on PATH — using fallback chain")
            return None

        env = {**os.environ, **account.env}
        try:
            payload = _fetch_app_server_rate_limits(codex_bin, env=env)
            windows = parse_app_server_rate_limits(payload)
        except SourceError as exc:
            self._health.record_api_failure(self.name, account.name)
            log.warning("codex: app-server failed (%s) — using fallback chain", exc)
            return None
        except Exception as exc:  # noqa: BLE001
            self._health.record_api_failure(self.name, account.name)
            log.warning(
                "codex: unexpected app-server error (%s) — using fallback chain",
                type(exc).__name__,
            )
            return None

        self._health.record_api_success(self.name, account.name)
        log.info(
            "codex: rate limits via app-server account=%s keys=%s",
            account.name,
            [w.key for w in windows],
        )
        return ScrapeOk(windows, source="api")

    def _try_jsonl(self, account: Account) -> ScrapeOk | None:
        """Attempt the session-file fallback. Returns None to fall through."""
        codex_home = Path(account.env.get("CODEX_HOME") or "~/.codex").expanduser()
        try:
            rate_limits = _latest_rollout_rate_limits(codex_home / "sessions")
            if rate_limits is None:
                log.info("codex: no rate_limits line in recent session files")
                return None
            windows = parse_session_rate_limits(rate_limits)
        except SourceUnavailable as exc:
            log.info("codex: jsonl fallback unavailable (%s)", exc)
            return None
        except Exception as exc:  # noqa: BLE001
            log.warning("codex: jsonl fallback failed (%s)", type(exc).__name__)
            return None

        log.info(
            "codex: rate limits via session jsonl account=%s keys=%s",
            account.name,
            [w.key for w in windows],
        )
        return ScrapeOk(windows, source="jsonl")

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
