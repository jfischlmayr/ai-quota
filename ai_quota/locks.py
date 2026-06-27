"""File-based locking using fcntl."""
from __future__ import annotations

import fcntl
import io
import logging
from pathlib import Path
from types import TracebackType

log = logging.getLogger(__name__)


class LockHeld(Exception):
    """Raised when a provider lock is already held by another process."""


class ProviderLock:
    """Non-blocking, exclusive file lock for a single provider.

    Usage::

        with ProviderLock("claude", lock_dir):
            ...  # only one process at a time
    """

    def __init__(self, provider: str, lock_dir: Path) -> None:
        self._provider = provider
        self._lock_dir = lock_dir
        self._lock_path = lock_dir / f"{provider}.lock"
        self._fd: io.TextIOWrapper | None = None

    def __enter__(self) -> ProviderLock:
        # Ensure the lock directory exists.
        self._lock_dir.mkdir(parents=True, exist_ok=True)

        self._fd = open(self._lock_path, "w")  # noqa: SIM115
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._fd.close()
            self._fd = None
            raise LockHeld(
                f"Lock for provider {self._provider!r} is already held "
                f"({self._lock_path})"
            )
        log.debug("Acquired lock for provider %s", self._provider)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            self._fd.close()
            self._fd = None
            log.debug("Released lock for provider %s", self._provider)
