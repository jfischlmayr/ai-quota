"""Stdlib-only HTTP server for the ai-quota web UI."""
from __future__ import annotations

import importlib.resources
import json
import logging
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ai_quota import reports
from ai_quota.config import Config
from ai_quota.storage import Storage

log = logging.getLogger(__name__)

_server_instance: HTTPServer | None = None


def _make_handler(
    config: Config, storage: Storage, start_time: float
) -> type[BaseHTTPRequestHandler]:
    """Return a request-handler class with *config* and *storage* closed over."""

    # Resolve the static directory once at handler-creation time.
    static_root = importlib.resources.files("ai_quota") / "static"

    class Handler(BaseHTTPRequestHandler):
        # Silence the default per-request stderr logging; we log at DEBUG.
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            log.debug("HTTP %s", format % args)

        # ----------------------------------------------------------------
        # Routing
        # ----------------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802
            try:
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path == "/":
                    self._serve_static_file("index.html")
                elif path.startswith("/static/"):
                    rel = path[len("/static/"):]
                    self._serve_static_file(rel)
                elif path == "/api/state":
                    self._handle_state()
                elif path == "/api/report":
                    self._handle_report(qs)
                elif path == "/api/events":
                    self._handle_events(qs)
                elif path == "/api/history":
                    self._handle_history(qs)
                elif path == "/api/status":
                    self._handle_status()
                else:
                    self._send_json({"error": "not found"}, status=404)
            except Exception:
                log.exception("Unhandled error in request handler for %s", self.path)
                self._send_json(
                    {"error": "internal server error"}, status=500
                )

        # ----------------------------------------------------------------
        # Static files
        # ----------------------------------------------------------------

        def _serve_static_file(self, rel_path: str) -> None:
            # Prevent path traversal.
            if ".." in rel_path or rel_path.startswith("/"):
                self._send_json({"error": "forbidden"}, status=403)
                return

            resource = static_root / rel_path
            try:
                data = resource.read_bytes()
            except (FileNotFoundError, OSError, TypeError):
                self._send_json({"error": "not found"}, status=404)
                return

            content_type, _ = mimetypes.guess_type(rel_path)
            if content_type is None:
                content_type = "application/octet-stream"

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        # ----------------------------------------------------------------
        # API handlers
        # ----------------------------------------------------------------

        def _handle_state(self) -> None:
            state = storage.read_state_json() or {}
            # Ensure all configured providers appear, even with no data yet.
            providers = state.setdefault("providers", {})
            for pname, pcfg in config.providers.items():
                if pcfg.enabled and pname not in providers:
                    providers[pname] = {
                        "accounts": {
                            ac.name: {"windows": {}, "last_scrape": None, "last_events": []}
                            for ac in pcfg.accounts
                        }
                    }
            self._send_json(state)

        def _handle_report(self, qs: dict[str, list[str]]) -> None:
            days = int(qs.get("days", ["7"])[0])
            provider: str | None = qs.get("provider", [None])[0]  # type: ignore[list-item]
            account: str | None = qs.get("account", [None])[0]  # type: ignore[list-item]
            result = reports.generate_report(
                storage, days, provider=provider, account=account
            )
            self._send_json(result)

        def _handle_events(self, qs: dict[str, list[str]]) -> None:
            days = int(qs.get("days", ["7"])[0])
            event_type: str | None = qs.get("type", [None])[0]  # type: ignore[list-item]
            provider: str | None = qs.get("provider", [None])[0]  # type: ignore[list-item]
            account: str | None = qs.get("account", [None])[0]  # type: ignore[list-item]
            result = reports.query_events(
                storage, days, event_type=event_type, provider=provider, account=account
            )
            self._send_json(result)

        def _handle_history(self, qs: dict[str, list[str]]) -> None:
            provider_vals = qs.get("provider")
            account_vals = qs.get("account")
            window_vals = qs.get("window")

            if not provider_vals or not account_vals or not window_vals:
                self._send_json(
                    {"error": "missing required parameters: provider, account, window"},
                    status=400,
                )
                return

            provider = provider_vals[0]
            account = account_vals[0]
            window_key = window_vals[0]
            days = int(qs.get("days", ["30"])[0])
            result = reports.query_history(
                storage, provider, account, window_key, days
            )
            self._send_json(result)

        def _handle_status(self) -> None:
            now = time.time()
            uptime_seconds = now - start_time

            providers_status: list[dict[str, Any]] = []
            for pname, pcfg in config.providers.items():
                if not pcfg.enabled:
                    continue
                for acct in pcfg.accounts:
                    last_scrape = storage.get_last_scrape_time(pname, acct.name)
                    consecutive_failures = storage.get_consecutive_failures(
                        pname, acct.name
                    )
                    launch_count = storage.get_launch_count_24h(pname, acct.name)
                    providers_status.append(
                        {
                            "provider": pname,
                            "account": acct.name,
                            "last_scrape_time": (
                                last_scrape.isoformat() if last_scrape else None
                            ),
                            "consecutive_failures": consecutive_failures,
                            "launch_count_24h": launch_count,
                        }
                    )

            config_summary: dict[str, Any] = {
                "log_level": config.log_level,
                "web_host": config.web.host,
                "web_port": config.web.port,
                "providers": [
                    {
                        "name": pname,
                        "enabled": pcfg.enabled,
                        "interval_minutes": pcfg.interval_minutes,
                        "accounts": [a.name for a in pcfg.accounts],
                    }
                    for pname, pcfg in config.providers.items()
                ],
            }

            self._send_json(
                {
                    "uptime_seconds": round(uptime_seconds, 1),
                    "providers": providers_status,
                    "config": config_summary,
                }
            )

        # ----------------------------------------------------------------
        # Helpers
        # ----------------------------------------------------------------

        def _send_json(self, data: Any, *, status: int = 200) -> None:
            body = json.dumps(data, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def start_web_server(config: Config, storage: Storage) -> None:
    """Start the HTTP server (blocking -- call from a daemon thread)."""
    global _server_instance  # noqa: PLW0603

    start_time = time.time()
    handler_class = _make_handler(config, storage, start_time)

    server = HTTPServer((config.web.host, config.web.port), handler_class)
    _server_instance = server

    log.info(
        "Web server listening on http://%s:%d", config.web.host, config.web.port
    )
    server.serve_forever()


def stop_web_server() -> None:
    """Shut down the running web server, if any."""
    global _server_instance  # noqa: PLW0603

    if _server_instance is not None:
        log.info("Shutting down web server")
        _server_instance.shutdown()
        _server_instance = None
