"""Scripted stand-in for tmux.Session, shared by the claude / antigravity scrape tests."""
from __future__ import annotations

import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import pytest

from ai_quota.tmux import TmuxTimeout

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fx(name: str) -> str:
    return (FIXTURES / name).read_text()


class FakeSession:
    """A screen text plus a key handler that may change it; records every key and text sent."""

    def __init__(self, screen: "str | Exception", on_key: "Callable[[FakeSession, str], str] | None" = None):
        self.screen = screen
        self.on_key = on_key
        self.keys: list[str] = []
        self.texts: list[str] = []

    def capture(self) -> str:
        if isinstance(self.screen, Exception):
            raise self.screen
        return self.screen

    def send_key(self, key: str) -> None:
        self.keys.append(key)
        if self.on_key is not None:
            self.screen = self.on_key(self, key)

    def send_text(self, text: str) -> None:
        self.texts.append(text)

    def wait_for(self, pattern: str, *, timeout: float = 30, interval: float = 0.5) -> str:
        """Same contract as Session.wait_for: poll the raw capture, TmuxTimeout on expiry."""
        compiled = re.compile(pattern, re.DOTALL)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            capture = self.capture()
            if compiled.search(capture):
                return capture
            time.sleep(interval)
        raise TmuxTimeout(f"Timed out after {timeout}s waiting for {pattern!r}")


def usage_after_enter(composer: str, panel: str) -> "Callable[[FakeSession, str], str]":
    """Key handler for a ready CLI: Enter after '/usage' was typed opens the panel. A key that
    answers a menu is a failure of the scraper, so Enter without '/usage' typed is refused here."""

    def on_key(sess: FakeSession, key: str) -> str:
        if key == "Enter":
            assert "/usage" in sess.texts, "Enter pressed on a screen that was not the ready composer"
            return panel
        return sess.screen

    return on_key


def install(monkeypatch: pytest.MonkeyPatch, module: Any, sess: FakeSession) -> None:
    @contextmanager
    def _fake_tmux_session(command, *, env=None, **kw):
        yield sess

    monkeypatch.setattr(module, "tmux_session", _fake_tmux_session)


def fast_sleep(monkeypatch: pytest.MonkeyPatch, hook: "Callable[[float], None] | None" = None) -> None:
    """Virtual clock: time.sleep returns at once but advances time.monotonic by the requested
    amount, so settle pauses and wait timeouts cost nothing (module-global, covering startup /
    claude / antigravity alike). *hook(seconds)* sees the requested duration first, to model a
    screen changing while the scraper waits."""
    real_monotonic = time.monotonic
    advanced = [0.0]

    def _sleep(seconds: float) -> None:
        if hook is not None:
            hook(seconds)
        advanced[0] += seconds

    monkeypatch.setattr(time, "sleep", _sleep)
    monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + advanced[0])
