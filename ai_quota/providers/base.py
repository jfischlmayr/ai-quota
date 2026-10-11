"""Provider protocol and shared data types."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Protocol, runtime_checkable


class WindowKey(str, enum.Enum):
    # Claude
    SESSION = "session"
    WEEK = "week"
    WEEK_SONNET = "week-sonnet"
    # Codex
    FIVE_HOUR = "5h"
    CODE_REVIEW_WEEK = "code-review-week"
    # Gemini
    DAILY_REQUESTS_PRO = "daily-requests-pro"
    DAILY_REQUESTS_FLASH = "daily-requests-flash"
    SESSION_TOKENS = "session-tokens"


@dataclass(frozen=True)
class Account:
    name: str
    env: dict[str, str] = field(default_factory=dict)
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class QuotaWindow:
    key: str
    label: str
    percent_used: int
    resets_at: datetime | None = None
    raw_text: str = ""


@dataclass(frozen=True)
class ScrapeOk:
    windows: list[QuotaWindow]
    # Where the values came from: "scrape" (tmux TUI capture) or "jsonl"
    # (codex rollout session files). Consumers may merge instead of replace
    # state windows for partial sources (see storage.apply_result_to_state).
    source: str = "scrape"
    # Sample time of the underlying data (e.g. the rollout-line timestamp).
    # None means "as fresh as the capture itself".
    fetched_at: datetime | None = None


@dataclass(frozen=True)
class ScrapeErr:
    reason: str


@dataclass(frozen=True)
class ScrapeSkip:
    """Provider decided nothing needs doing this cycle (not an error)."""

    reason: str


ScrapeResult = ScrapeOk | ScrapeErr | ScrapeSkip

def validate_scraped_windows(
    windows: list[QuotaWindow],
    *,
    reset_optional: Callable[[QuotaWindow], bool] | None = None,
) -> str | None:
    """Reason to REJECT a tmux-scraped window set, or None if it may be stored.

    A scrape is the authoritative replacement of the stored windows, so a half-parsed one is worse
    than none: a window without a reset time means the row was only partly understood (a changed
    reset format, a panel caught mid-render, a status-line fragment taken for a limit row), and the
    percentage next to it is then not trustworthy either -- "0 %" with no reset time is exactly how
    such a failure used to look. Reject it so the last good value stays (and visibly ages) instead.

    Every window needs 0..100 % and a reset time. ``reset_optional(window)`` names the windows for
    which a missing reset time is a legitimate reading rather than a parse failure: claude and
    antigravity print no reset for a window that has not started (0 % used), so requiring one
    there would reject every idle reading and freeze the stored value.
    """
    if not windows:
        return "parse-empty"
    for w in windows:
        if not 0 <= w.percent_used <= 100:
            return f"percent-out-of-range: {w.key}={w.percent_used}"
    missing = [
        w.key
        for w in windows
        if w.resets_at is None and not (reset_optional is not None and reset_optional(w))
    ]
    if missing:
        return f"reset-unparsed: {','.join(missing)}"
    return None


ALLOWED_SLASH_COMMANDS = frozenset({"/status", "/stats", "/stats model", "/usage"})
ALLOWED_NAV_KEYS = frozenset({"Enter", "Right", "Left", "Up", "Down", "Tab", "Escape", "BSpace"})


def validate_send_text(text: str) -> None:
    """Raise ValueError if text is not a whitelisted slash command or nav key."""
    if text in ALLOWED_SLASH_COMMANDS:
        return
    if text in ALLOWED_NAV_KEYS:
        return
    raise ValueError(f"Blocked send_text({text!r}): only slash commands and nav keys allowed")


@runtime_checkable
class Provider(Protocol):
    name: str

    def accounts(self) -> list[Account]: ...

    def scrape(self, account: Account, timeout: int = 90) -> ScrapeResult: ...
