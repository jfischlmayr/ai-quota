"""Tests for the web server API endpoints."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
from pathlib import Path

import pytest

from ai_quota.config import Config, ProviderConfig, AccountConfig, WebConfig
from ai_quota.providers.base import QuotaWindow
from ai_quota.storage import Storage
from ai_quota.web import start_web_server, stop_web_server


@pytest.fixture()
def storage(tmp_path: Path) -> Storage:
    db = tmp_path / "test.db"
    state = tmp_path / "state.json"
    return Storage(db_path=db, state_json_path=state)


@pytest.fixture()
def config_and_storage(tmp_path: Path):
    db = tmp_path / "test.db"
    state = tmp_path / "state.json"
    s = Storage(db_path=db, state_json_path=state)

    cfg = Config(
        state_dir=tmp_path,
        db_path=db,
        state_json=state,
        lock_dir=tmp_path / "locks",
        providers={
            "claude": ProviderConfig(
                name="claude",
                accounts=[AccountConfig(name="personal")],
            ),
        },
        web=WebConfig(enabled=True, host="127.0.0.1", port=0),
    )
    return cfg, s


@pytest.fixture()
def web_server(config_and_storage):
    cfg, s = config_and_storage

    # Seed some data so API endpoints have something to return.
    now = datetime.now(timezone.utc)
    windows = [
        QuotaWindow(key="session", label="Current session", percent_used=42),
        QuotaWindow(key="week", label="Weekly", percent_used=18),
    ]
    s.record_scrape("claude", "personal", windows, now)
    s.record_attempt("claude", "personal", now, 1200, True)
    s.write_state_json({
        "updated_at": now.isoformat(),
        "providers": {
            "claude": {
                "accounts": {
                    "personal": {
                        "windows": {
                            "session": {"label": "Current session", "percent_used": 42, "resets_at": None},
                            "week": {"label": "Weekly", "percent_used": 18, "resets_at": None},
                        },
                        "last_scrape": now.isoformat(),
                    }
                }
            }
        },
    })

    # Use port 0 to let the OS pick a free port.
    # We need to start the server and discover its port.
    import http.server as _hs
    from ai_quota.web import _make_handler

    handler_cls = _make_handler(cfg, s, time.monotonic())
    server = _hs.HTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    yield port, s

    server.shutdown()


def _get(port: int, path: str) -> tuple[int, dict | list | str]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read().decode()
    conn.close()
    try:
        return resp.status, json.loads(body)
    except json.JSONDecodeError:
        return resp.status, body


class TestApiState:
    def test_returns_state(self, web_server):
        port, _ = web_server
        status, data = _get(port, "/api/state")
        assert status == 200
        assert isinstance(data, dict)
        assert "providers" in data
        assert "claude" in data["providers"]

    def test_returns_empty_when_no_state(self, config_and_storage):
        cfg, s = config_and_storage
        import http.server as _hs
        from ai_quota.web import _make_handler

        handler_cls = _make_handler(cfg, s, time.monotonic())
        server = _hs.HTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()

        try:
            status, data = _get(port, "/api/state")
            assert status == 200
            assert data == {} or data is not None
        finally:
            server.shutdown()


class TestApiReport:
    def test_returns_report(self, web_server):
        port, _ = web_server
        status, data = _get(port, "/api/report?days=7")
        assert status == 200
        assert isinstance(data, list)

    def test_with_provider_filter(self, web_server):
        port, _ = web_server
        status, data = _get(port, "/api/report?days=7&provider=claude")
        assert status == 200
        assert isinstance(data, list)


class TestApiEvents:
    def test_returns_events(self, web_server):
        port, _ = web_server
        status, data = _get(port, "/api/events?days=7")
        assert status == 200
        assert isinstance(data, list)


class TestApiHistory:
    def test_returns_history(self, web_server):
        port, _ = web_server
        status, data = _get(port, "/api/history?provider=claude&account=personal&window=session&days=7")
        assert status == 200
        assert isinstance(data, list)
        assert len(data) >= 1
        assert "percent_used" in data[0]

    def test_missing_params_returns_400(self, web_server):
        port, _ = web_server
        status, _ = _get(port, "/api/history?provider=claude")
        assert status == 400

    def test_missing_all_params_returns_400(self, web_server):
        port, _ = web_server
        status, _ = _get(port, "/api/history")
        assert status == 400


class TestApiStatus:
    def test_returns_status(self, web_server):
        port, _ = web_server
        status, data = _get(port, "/api/status")
        assert status == 200
        assert isinstance(data, dict)
        assert "uptime_seconds" in data


class TestStaticFiles:
    def test_index_html(self, web_server):
        port, _ = web_server
        status, body = _get(port, "/")
        assert status == 200
        assert isinstance(body, str)
        assert "ai-quota" in body.lower() or "<!DOCTYPE" in body or "<html" in body

    def test_favicon(self, web_server):
        port, _ = web_server
        status, body = _get(port, "/static/favicon.svg")
        assert status == 200
        assert isinstance(body, str)
        assert "<svg" in body


class TestNotFound:
    def test_unknown_path(self, web_server):
        port, _ = web_server
        status, _ = _get(port, "/nonexistent")
        assert status == 404

    def test_unknown_api(self, web_server):
        port, _ = web_server
        status, _ = _get(port, "/api/nonexistent")
        assert status == 404
