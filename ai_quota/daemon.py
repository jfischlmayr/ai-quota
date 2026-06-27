"""Top-level daemon with sd_notify integration."""
from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
from types import FrameType

from ai_quota.config import Config
from ai_quota.scheduler import Scheduler
from ai_quota.storage import Storage

log = logging.getLogger(__name__)


def _sd_notify(msg: str) -> None:
    """Send a notification to systemd via $NOTIFY_SOCKET, if set."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        if addr.startswith("@"):
            addr = "\0" + addr[1:]
        sock.sendto(msg.encode(), addr)
    finally:
        sock.close()


def _setup_logging(level_name: str) -> None:
    """Configure the root logger for the daemon."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def _watchdog_loop(stop_event: threading.Event) -> None:
    """Periodically send WATCHDOG=1 to systemd while the daemon is running."""
    # Only run if WATCHDOG_USEC is set (systemd watchdog enabled).
    watchdog_usec = os.environ.get("WATCHDOG_USEC")
    if not watchdog_usec:
        return
    try:
        interval_sec = int(watchdog_usec) / 1_000_000 / 2  # ping at half the timeout
    except (ValueError, ZeroDivisionError):
        return

    if interval_sec <= 0:
        return

    log.debug("Watchdog loop started — interval %.1fs", interval_sec)
    while not stop_event.wait(timeout=interval_sec):
        _sd_notify("WATCHDOG=1")
    log.debug("Watchdog loop stopped")


def run_daemon(config: Config, *, enable_web: bool = True) -> None:
    """Entry point for ``ai-quota daemon``."""
    _setup_logging(config.log_level)
    log.info("ai-quota daemon starting (log_level=%s)", config.log_level)

    # Ensure state directories exist.
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.lock_dir.mkdir(parents=True, exist_ok=True)

    # Create storage.
    storage = Storage(db_path=config.db_path, state_json_path=config.state_json)

    # Create and start the scheduler.
    scheduler = Scheduler(config=config, storage=storage)

    # --- Signal handling ---
    shutdown_event = threading.Event()

    def _handle_term(signum: int, frame: FrameType | None) -> None:
        sig_name = signal.Signals(signum).name
        log.info("Received %s — shutting down", sig_name)
        scheduler.stop()
        shutdown_event.set()

    def _handle_hup(signum: int, frame: FrameType | None) -> None:
        log.info("Received SIGHUP — config reload not yet supported")

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)
    signal.signal(signal.SIGHUP, _handle_hup)

    # Start the watchdog thread.
    watchdog_thread = threading.Thread(
        target=_watchdog_loop, args=(shutdown_event,), daemon=True
    )
    watchdog_thread.start()

    # Start the web UI server if enabled.
    if enable_web and config.web.enabled:
        from ai_quota.web import start_web_server

        web_thread = threading.Thread(
            target=start_web_server,
            args=(config, storage),
            daemon=True,
        )
        web_thread.start()
        log.info(
            "Web UI available at http://%s:%d",
            config.web.host,
            config.web.port,
        )

    # Notify systemd we are ready.
    _sd_notify("READY=1")
    log.info("ai-quota daemon ready")

    # Run the scheduler (blocks until stop is called).
    try:
        scheduler.run()
    except Exception:
        log.exception("Scheduler exited with unhandled exception")
        raise
    finally:
        shutdown_event.set()
        _sd_notify("STOPPING=1")
        log.info("ai-quota daemon exited")
