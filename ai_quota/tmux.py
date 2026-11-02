"""Tmux session management for CLI scraping."""
from __future__ import annotations

import logging
import re
import subprocess
import time
import uuid
from contextlib import contextmanager
from typing import Generator

from ai_quota.providers.base import ALLOWED_NAV_KEYS, ALLOWED_SLASH_COMMANDS

log = logging.getLogger(__name__)

_TMUX_BIN = "tmux"
# Dedicated tmux server socket so ai-quota's scrape sessions are isolated from
# the user's default tmux server. If another tool restarts or replaces that
# server (some terminal/session managers own and recreate the default socket),
# our long-lived daemon's sessions would otherwise be desynced.
_SOCKET_NAME = "ai-quota"
_DEFAULT_WIDTH = 220
_DEFAULT_HEIGHT = 60


class TmuxError(Exception):
    pass


class TmuxTimeout(TmuxError):
    pass


class TmuxSessionGone(TmuxError):
    """The tmux session (or its server) no longer exists -- the CLI inside exited."""


def _run(
    *args: str, timeout: float = 10, check: bool = True
) -> subprocess.CompletedProcess[str]:
    cmd = [_TMUX_BIN, "-L", _SOCKET_NAME, *args]
    log.debug("tmux cmd=%s", cmd)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


class Session:
    """A detached tmux session wrapping a CLI process."""

    def __init__(
        self,
        command: str,
        *,
        env: dict[str, str] | None = None,
        width: int = _DEFAULT_WIDTH,
        height: int = _DEFAULT_HEIGHT,
        session_prefix: str = "aq",
        cwd: str | None = None,
    ) -> None:
        self.session_name = f"{session_prefix}-{uuid.uuid4().hex[:12]}"
        self._command = command
        self._env = env or {}
        self._width = width
        self._height = height
        self._cwd = cwd
        self._alive = False

    def start(self) -> None:
        env_args: list[str] = []
        for k, v in self._env.items():
            env_args.extend(["-e", f"{k}={v}"])
        # No cwd: tmux starts the CLI in the caller's cwd, as before.
        cwd_args = ["-c", self._cwd] if self._cwd else []
        _run(
            "new-session",
            "-d",
            "-s", self.session_name,
            "-x", str(self._width),
            "-y", str(self._height),
            *cwd_args,
            *env_args,
            self._command,
        )
        self._alive = True
        log.info("tmux session started name=%s cmd=%s", self.session_name, self._command)

    def kill(self) -> None:
        if not self._alive:
            return
        _run("kill-session", "-t", self.session_name, check=False)
        self._alive = False
        log.info("tmux session killed name=%s", self.session_name)

    def send_text(self, text: str) -> None:
        if text not in ALLOWED_SLASH_COMMANDS and text not in ALLOWED_NAV_KEYS:
            raise ValueError(
                f"Blocked send_text({text!r}): only slash commands and nav keys allowed"
            )
        _run("send-keys", "-t", self.session_name, text, "")

    def send_key(self, key: str) -> None:
        if key not in ALLOWED_NAV_KEYS:
            raise ValueError(f"Blocked send_key({key!r}): not in nav key allowlist")
        _run("send-keys", "-t", self.session_name, key)

    def capture(self) -> str:
        try:
            result = _run("capture-pane", "-t", self.session_name, "-p", "-e")
        except subprocess.CalledProcessError as exc:
            # tmux exits 1 for "can't find session" / "no server running". Surface it as
            # what it means (the CLI exited) instead of a raw CalledProcessError.
            raise TmuxSessionGone(
                f"tmux session {self.session_name} is gone (exit {exc.returncode}); "
                "the CLI inside exited early"
            ) from exc
        return result.stdout

    def wait_for(
        self,
        pattern: str,
        *,
        timeout: float = 30,
        interval: float = 0.5,
    ) -> str:
        """Poll capture until pattern matches or timeout. Returns the matching capture."""
        compiled = re.compile(pattern, re.DOTALL)
        deadline = time.monotonic() + timeout
        last_capture = ""
        while time.monotonic() < deadline:
            last_capture = self.capture()
            if compiled.search(last_capture):
                return last_capture
            time.sleep(interval)
        raise TmuxTimeout(
            f"Timed out after {timeout}s waiting for {pattern!r} "
            f"in session {self.session_name}"
        )

    def wait_for_all(
        self,
        patterns: list[str],
        *,
        timeout: float = 30,
        interval: float = 0.5,
    ) -> str:
        """Wait until ALL patterns are present in a single capture."""
        compiled = [re.compile(p, re.DOTALL) for p in patterns]
        deadline = time.monotonic() + timeout
        last_capture = ""
        while time.monotonic() < deadline:
            last_capture = self.capture()
            if all(c.search(last_capture) for c in compiled):
                return last_capture
            time.sleep(interval)
        raise TmuxTimeout(
            f"Timed out after {timeout}s waiting for all patterns "
            f"in session {self.session_name}"
        )


@contextmanager
def tmux_session(
    command: str,
    *,
    env: dict[str, str] | None = None,
    width: int = _DEFAULT_WIDTH,
    height: int = _DEFAULT_HEIGHT,
    session_prefix: str = "aq",
    cwd: str | None = None,
) -> Generator[Session, None, None]:
    """Context manager that starts and guarantees cleanup of a tmux session."""
    sess = Session(
        command,
        env=env,
        width=width,
        height=height,
        session_prefix=session_prefix,
        cwd=cwd,
    )
    sess.start()
    try:
        yield sess
    finally:
        sess.kill()
