"""Provider protocol and shared data types."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable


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
