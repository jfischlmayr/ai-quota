"""Codex tmux scrape: reset-time parsing (12h AM/PM), chrome vs. limit rows, rejection of
half-parsed captures, startup-prompt handling (update prompt must never be accepted), and the
forced `refresh` path.

Regression story (2026-10): the weekly value froze at "0 %, no reset" and `refresh` said
"skip (jsonl stale but tmux scraped recently)" for an hour at a time. Causes, each pinned here:

* codex-cli 0.162 prints "(resets 12:46 AM on 18 Oct)"; the parser only knew 24h "HH:MM" -> the
  window came back with resets_at=None and was stored anyway (planted bad capture below).
* the composer/status line ("Context 0% used . weekly 100% left") is chrome, not a limit row.
* the "Update available" prompt starts with a selected "> 1. Update now" row; the old "is codex
  ready?" check matched the menu cursor, the next Enter accepted the update, codex exited and the
  scrape died with "capture-pane ... exit status 1" every 30 minutes for days.
* `ai-quota refresh` went through the same skip rule as the daemon, and `--provider` given before
  the subcommand was ignored (every provider was scraped).
"""
from __future__ import annotations

import logging
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_quota import __main__ as cli
from ai_quota.config import AccountConfig, Config, ProviderConfig
from ai_quota.providers import codex
from ai_quota.providers.base import Account, QuotaWindow, ScrapeErr, ScrapeOk, ScrapeSkip
from ai_quota.providers.codex import (
    CodexProvider,
    _parse_status,
    _try_parse_reset,
    decide_source,
    validate_scraped_windows,
)
from ai_quota.storage import Storage
from ai_quota.tmux import Session, TmuxSessionGone

FIXTURES = Path(__file__).resolve().parent / "fixtures"
NOW_LOCAL = datetime(2026, 10, 11, 0, 50)
NOW = datetime(2026, 10, 11, 0, 50, tzinfo=timezone.utc)


def _fx(name: str) -> str:
    return (FIXTURES / name).read_text()


def _min(n: float) -> timedelta:
    return timedelta(minutes=n)


# ── reset parsing ───────────────────────────────────────────────────


DEC = datetime(2026, 12, 28, 9, 0)


@pytest.mark.parametrize(
    "text, now, expected",
    [
        ("12:46 AM on 18 Oct", NOW_LOCAL, datetime(2026, 10, 18, 0, 46)),
        ("11:46 PM on 17 Oct", NOW_LOCAL, datetime(2026, 10, 17, 23, 46)),
        ("12:00 PM on 3 Jan", DEC, datetime(2027, 1, 3, 12, 0)),  # no year printed -> next year
        ("1:05 pm on 18 Oct", NOW_LOCAL, datetime(2026, 10, 18, 13, 5)),
        ("04:13 on 19 May", NOW_LOCAL, datetime(2026, 5, 19, 4, 13)),  # 24h, still supported
        ("18:55 on 21 Sep", NOW_LOCAL, datetime(2026, 9, 21, 18, 55)),
        ("12:46 AM on Oct 18", NOW_LOCAL, datetime(2026, 10, 18, 0, 46)),
        ("23:55", NOW_LOCAL, datetime(2026, 10, 11, 23, 55)),  # time only -> next occurrence
        ("12:10 AM", NOW_LOCAL, datetime(2026, 10, 12, 0, 10)),  # 00:10 already passed today
        ("5:05 PM", NOW_LOCAL, datetime(2026, 10, 11, 17, 5)),
    ],
)
def test_try_parse_reset_formats(text: str, now: datetime, expected: datetime) -> None:
    assert _try_parse_reset(text, now=now) == expected


@pytest.mark.parametrize(
    "text", ["tomorrow around noon", "13:00 PM on 3 Jan", "25:00", "in 2h 5m", "12:46 AM on 31 Foo", ""]
)
def test_try_parse_reset_garbage_is_none(text: str) -> None:
    assert _try_parse_reset(text, now=NOW_LOCAL) is None


# ── limit rows vs. chrome ───────────────────────────────────────────


def test_parse_0162_panel_weekly_only(caplog: pytest.LogCaptureFixture) -> None:
    """The real 0.162.1 panel: one weekly row, 12h reset; the composer and the bottom status line
    ("Context 0% used . weekly 100% left") must not yield a phantom window or a warning."""
    with caplog.at_level(logging.WARNING, logger="ai_quota.providers.codex"):
        windows = _parse_status(_fx("codex_status_0162.txt"), now=NOW_LOCAL)
    assert windows is not None
    assert [w.key for w in windows] == ["week"]
    w = windows[0]
    assert w.percent_used == 0  # 100% left
    assert w.resets_at == datetime(2026, 10, 18, 0, 46)
    assert w.label == "Weekly · all models"
    assert "could not classify" not in caplog.text
    assert validate_scraped_windows(windows) is None


def test_status_line_and_composer_alone_are_not_a_window(caplog: pytest.LogCaptureFixture) -> None:
    """Planted bad capture: only the composer + status line is on screen. The old parser read the
    composer line as a label ("could not classify label '> Ask Codex to do anything'") and the
    status-line percentage as a window. Now: nothing loaded yet -> None, no warning."""
    with caplog.at_level(logging.WARNING, logger="ai_quota.providers.codex"):
        assert _parse_status(_fx("codex_composer_0162.txt")) is None
    assert "could not classify" not in caplog.text


def test_panel_frame_without_values_is_not_loaded() -> None:
    assert _parse_status(_fx("codex_status_0162_notloaded.txt")) is None


def test_validate_scraped_windows() -> None:
    ok = QuotaWindow("week", "Weekly", 10, resets_at=NOW_LOCAL)
    assert validate_scraped_windows([ok]) is None
    assert validate_scraped_windows([]) == "parse-empty"
    no_reset = QuotaWindow("week", "Weekly", 0, resets_at=None)
    assert validate_scraped_windows([ok, no_reset]) == "reset-unparsed: week"
    assert validate_scraped_windows([QuotaWindow("5h", "5h", 140, resets_at=NOW_LOCAL)]).startswith(
        "percent-out-of-range"
    )
    assert validate_scraped_windows([QuotaWindow("5h", "5h", -3, resets_at=NOW_LOCAL)]).startswith(
        "percent-out-of-range"
    )


# ── scripted tmux session ───────────────────────────────────────────


class FakeSession:
    """Stands in for tmux.Session: a screen text plus a key handler that may change it."""

    def __init__(self, screen, on_key=None) -> None:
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


@pytest.fixture()
def fast_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    real_sleep = time.sleep
    monkeypatch.setattr(codex.time, "sleep", lambda s: real_sleep(min(s, 0.01)))


def _install(monkeypatch: pytest.MonkeyPatch, sess: FakeSession) -> list[dict]:
    envs: list[dict] = []

    @contextmanager
    def _fake_tmux_session(command, *, env=None, **kw):
        envs.append(dict(env or {}))
        yield sess

    monkeypatch.setattr(codex, "tmux_session", _fake_tmux_session)
    return envs


def _status_after_enter(final_screen: str):
    """Composer; once '/status' was typed and Enter pressed, show *final_screen*."""

    def on_key(sess: FakeSession, key: str):
        if key == "Enter" and "/status" in sess.texts:
            return final_screen
        return sess.screen

    return on_key


def _provider(tmp_path: Path) -> tuple[CodexProvider, Account]:
    home = tmp_path / "codex-home"
    provider = CodexProvider(
        [AccountConfig(name="default", env={"CODEX_HOME": str(home)})],
        state_dir=tmp_path / "state",
        state_json_path=tmp_path / "state" / "state.json",
    )
    return provider, Account(name="default", env={"CODEX_HOME": str(home)})


def test_scrape_happy_path_0162(tmp_path: Path, monkeypatch, fast_clock) -> None:
    provider, account = _provider(tmp_path)
    sess = FakeSession(_fx("codex_composer_0162.txt"), _status_after_enter(_fx("codex_status_0162.txt")))
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=2, force=True)
    assert isinstance(result, ScrapeOk)
    [w] = result.windows
    assert (w.key, w.percent_used) == ("week", 0)
    assert w.resets_at is not None and (w.resets_at.month, w.resets_at.day) == (10, 18)
    assert sess.texts == ["/status"]
    assert provider._read_tmux_marker("default") is not None


def test_planted_bad_capture_is_not_stored_as_zero_percent(
    tmp_path: Path, monkeypatch, fast_clock
) -> None:
    """The row parses (100% left -> 0 % used) but its reset time is unreadable. That used to be
    stored as 'week 0 %, no reset'. It must be a failed scrape: ScrapeErr, no tmux marker."""
    provider, account = _provider(tmp_path)
    sess = FakeSession(
        _fx("codex_composer_0162.txt"), _status_after_enter(_fx("codex_status_0162_badreset.txt"))
    )
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=2, force=True)
    assert isinstance(result, ScrapeErr)
    assert result.reason == "reset-unparsed: week"
    assert provider._read_tmux_marker("default") is None  # a failure must not arm the skip rule


def test_panel_never_loading_is_an_error_not_zero(tmp_path: Path, monkeypatch, fast_clock) -> None:
    provider, account = _provider(tmp_path)
    sess = FakeSession(
        _fx("codex_composer_0162.txt"), _status_after_enter(_fx("codex_status_0162_notloaded.txt"))
    )
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=1, force=True)
    assert isinstance(result, ScrapeErr) and result.reason == "codex-status-not-loaded"


# ── startup prompts ─────────────────────────────────────────────────


def test_update_prompt_is_skipped_never_accepted(tmp_path: Path, monkeypatch, fast_clock) -> None:
    """'Update now' is the pre-selected row; Enter would run `npm install -g` and exit codex."""
    provider, account = _provider(tmp_path)

    def on_key(sess: FakeSession, key: str):
        if "Update now" in sess.screen:
            assert key != "Enter", "update prompt accepted"
            assert key == "Escape"
            return _fx("codex_composer_0162.txt")
        return _status_after_enter(_fx("codex_status_0162.txt"))(sess, key)

    sess = FakeSession(_fx("codex_update_prompt_0162.txt"), on_key)
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=2, force=True)
    assert isinstance(result, ScrapeOk)
    assert sess.keys[0] == "Escape"


def test_late_update_prompt_after_status_typed_is_skipped(
    tmp_path: Path, monkeypatch, fast_clock
) -> None:
    """codex 0.162 renders the composer first and pops the update menu asynchronously, i.e.
    after '/status' was already typed. The submit Enter then accepted 'Update now'."""
    provider, account = _provider(tmp_path)

    def on_key(sess: FakeSession, key: str):
        if "Update now" in sess.screen:
            assert key != "Enter", "update prompt accepted"
            assert key == "Escape"
            return _fx("codex_composer_0162.txt")
        return _status_after_enter(_fx("codex_status_0162.txt"))(sess, key)

    sess = FakeSession(_fx("codex_composer_0162.txt"), on_key)
    real_send_text = sess.send_text

    def send_text(text: str) -> None:
        real_send_text(text)
        if len(sess.texts) == 1:
            sess.screen = _fx("codex_update_prompt_0162.txt")

    sess.send_text = send_text
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=2, force=True)
    assert isinstance(result, ScrapeOk)
    assert "Escape" in sess.keys
    assert sess.texts == ["/status", "/status"]


def test_update_prompt_that_will_not_go_away_fails_without_enter(
    tmp_path: Path, monkeypatch, fast_clock
) -> None:
    provider, account = _provider(tmp_path)
    sess = FakeSession(_fx("codex_update_prompt_0162.txt"))  # ignores every key
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=2, force=True)
    assert isinstance(result, ScrapeErr)
    assert result.reason.startswith("codex-blocked-by-prompt")
    assert "Enter" not in sess.keys


@pytest.mark.parametrize("fixture", ["codex_trust_prompt.txt", "codex_trust_folder.txt"])
def test_startup_trust_prompt_fails_without_any_key(
    tmp_path: Path, monkeypatch, fast_clock, fixture: str
) -> None:
    """Enter would save a permanent trust decision for the daemon's cwd ($HOME); Escape is
    "Quit". The trust prompt is the operator's decision: no key, a readable error instead."""
    provider, account = _provider(tmp_path)
    sess = FakeSession(_fx(fixture))
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=2, force=True)
    assert isinstance(result, ScrapeErr)
    assert result.reason == codex.TRUST_REQUIRED
    assert result.reason.startswith("codex-trust-required")
    assert sess.keys == []
    assert sess.texts == []


def test_late_trust_prompt_after_status_typed_fails_without_any_key(
    tmp_path: Path, monkeypatch, fast_clock
) -> None:
    """2026-11, mectec: the trust prompt showed up after '/status' was typed and the late-menu
    path dismissed it with Escape, i.e. "Quit": codex exited and tmux reported exit 1."""
    provider, account = _provider(tmp_path)
    sess = FakeSession(_fx("codex_composer_0162.txt"))
    real_send_text = sess.send_text

    def send_text(text: str) -> None:
        real_send_text(text)
        sess.screen = _fx("codex_trust_folder.txt")

    sess.send_text = send_text
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=2, force=True)
    assert isinstance(result, ScrapeErr)
    assert result.reason == codex.TRUST_REQUIRED
    assert sess.keys == []
    assert sess.texts == ["/status"]


def test_update_menu_mentioning_trust_is_still_only_skipped(
    tmp_path: Path, monkeypatch, fast_clock
) -> None:
    """The word 'trust' elsewhere on an update menu screen must not turn it into a trust prompt."""
    provider, account = _provider(tmp_path)
    screen = "  Trust and safety notes in the release\n" + _fx("codex_update_prompt_0162.txt")

    def on_key(sess: FakeSession, key: str):
        if "Update now" in sess.screen:
            assert key == "Escape"
            return _fx("codex_composer_0162.txt")
        return _status_after_enter(_fx("codex_status_0162.txt"))(sess, key)

    sess = FakeSession(screen, on_key)
    _install(monkeypatch, sess)
    assert isinstance(provider.scrape(account, timeout=2, force=True), ScrapeOk)
    assert sess.keys[0] == "Escape"


def test_ansi_coloured_prompt_is_still_recognised(tmp_path: Path, monkeypatch, fast_clock) -> None:
    """capture() uses `tmux capture-pane -e`: a colour code sits in front of the '>' cursor."""
    provider, account = _provider(tmp_path)
    coloured = _fx("codex_update_prompt_0162.txt").replace("› 1.", "\x1b[1m\x1b[36m›\x1b[39m 1.")

    def on_key(sess: FakeSession, key: str):
        assert key == "Escape"
        return _fx("codex_composer_0162.txt")

    sess = FakeSession(coloured, on_key)
    _install(monkeypatch, sess)
    provider.scrape(account, timeout=2, force=True)
    assert sess.keys[0] == "Escape"


def test_vanished_session_is_a_readable_error(tmp_path: Path, monkeypatch, fast_clock) -> None:
    provider, account = _provider(tmp_path)
    sess = FakeSession(TmuxSessionGone("tmux session aq-x is gone (exit 1); the CLI inside exited early"))
    _install(monkeypatch, sess)
    result = provider.scrape(account, timeout=2, force=True)
    assert isinstance(result, ScrapeErr)
    assert result.reason.startswith("tmux: ") and "exited early" in result.reason


def test_tmux_capture_maps_called_process_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*a, **k):
        raise subprocess.CalledProcessError(1, ["tmux"])

    monkeypatch.setattr("ai_quota.tmux._run", _boom)
    with pytest.raises(TmuxSessionGone):
        Session("codex").capture()


def test_scrape_pins_codex_home_for_the_tmux_session(
    tmp_path: Path, monkeypatch, fast_clock
) -> None:
    """The scraped account must be the one the jsonl source reads, not whatever CODEX_HOME the
    invoking shell exports."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "some-other-account"))
    provider, account = _provider(tmp_path)
    sess = FakeSession(_fx("codex_composer_0162.txt"), _status_after_enter(_fx("codex_status_0162.txt")))
    envs = _install(monkeypatch, sess)
    provider.scrape(account, timeout=2, force=True)
    assert envs == [{"CODEX_HOME": str(tmp_path / "codex-home")}]


def test_scrape_starts_codex_without_the_update_check(
    tmp_path: Path, monkeypatch, fast_clock
) -> None:
    """The update menu pops up after "/status" is typed; the scrape turns the check off."""
    provider, account = _provider(tmp_path)
    sess = FakeSession(_fx("codex_composer_0162.txt"), _status_after_enter(_fx("codex_status_0162.txt")))
    commands: list[str] = []

    @contextmanager
    def _fake_tmux_session(command, *, env=None, **kw):
        commands.append(command)
        yield sess

    monkeypatch.setattr(codex, "tmux_session", _fake_tmux_session)
    provider.scrape(account, timeout=2, force=True)
    assert commands == ["codex -c check_for_update_on_startup=false"]


# ── forced refresh vs. the skip rule ────────────────────────────────


def _write_rollout(home: Path, age: timedelta) -> None:
    import json

    ts = datetime.now(timezone.utc) - age
    day = home / "sessions" / "2026" / "10" / "06"
    day.mkdir(parents=True, exist_ok=True)
    line = {
        "timestamp": ts.isoformat().replace("+00:00", "Z"),
        "payload": {
            "rate_limits": {
                "primary": {
                    "used_percent": 82.0,
                    "window_minutes": 10080,
                    "resets_at": int((datetime.now(timezone.utc) + timedelta(days=2)).timestamp()),
                },
                "secondary": None,
            }
        },
    }
    (day / "rollout-x.jsonl").write_text(json.dumps(line) + "\n")


def _write_state(provider: CodexProvider, window: dict | None) -> None:
    import json

    windows = {"week": window} if window else {}
    provider._state_json_path.parent.mkdir(parents=True, exist_ok=True)
    provider._state_json_path.write_text(
        json.dumps({"providers": {"codex": {"accounts": {"default": {"windows": windows}}}}})
    )


GOOD_WINDOW = {
    "label": "Weekly · all models",
    "percent_used": 30,
    "resets_at": (datetime.now() + timedelta(days=3)).isoformat(timespec="seconds"),
}


def test_forced_refresh_scrapes_despite_recent_tmux_scrape(tmp_path: Path, monkeypatch) -> None:
    """Exact situation from the log: jsonl stale, tmux scraped 10 min ago -> daemon skips, but an
    explicit refresh must go to tmux."""
    provider, account = _provider(tmp_path)
    _write_rollout(tmp_path / "codex-home", timedelta(hours=100))
    _write_state(provider, GOOD_WINDOW)
    provider._write_tmux_marker("default", datetime.now(timezone.utc) - _min(10))
    scraped = ScrapeOk(windows=[QuotaWindow("week", "Weekly · all models", 5, resets_at=NOW_LOCAL)])
    calls: list[int] = []
    monkeypatch.setattr(provider, "_scrape_inner", lambda *a, **k: calls.append(1) or scraped)

    assert isinstance(provider.scrape(account), ScrapeSkip)  # daemon behaviour unchanged
    assert calls == []
    assert provider.scrape(account, force=True) is scraped
    assert calls == [1]


def test_forced_refresh_ignores_even_a_fresh_jsonl(tmp_path: Path, monkeypatch) -> None:
    """The rollout files only know this machine; the account is shared. refresh = server value."""
    provider, account = _provider(tmp_path)
    _write_rollout(tmp_path / "codex-home", timedelta(minutes=5))
    scraped = ScrapeOk(windows=[QuotaWindow("week", "Weekly · all models", 5, resets_at=NOW_LOCAL)])
    monkeypatch.setattr(provider, "_scrape_inner", lambda *a, **k: scraped)
    assert provider.scrape(account, force=True) is scraped
    assert provider.scrape(account, force=True).source == "scrape"


def test_daemon_rescrapes_implausible_stored_state(tmp_path: Path, monkeypatch) -> None:
    """Stored '0 %, no reset' (what a half-parsed scrape left behind) must not freeze for an hour."""
    provider, account = _provider(tmp_path)
    _write_rollout(tmp_path / "codex-home", timedelta(hours=100))
    provider._write_tmux_marker("default", datetime.now(timezone.utc) - _min(12))
    scraped = ScrapeOk(windows=[QuotaWindow("week", "Weekly · all models", 5, resets_at=NOW_LOCAL)])
    monkeypatch.setattr(provider, "_scrape_inner", lambda *a, **k: scraped)

    _write_state(provider, {"label": "Weekly · all models", "percent_used": 0, "resets_at": None})
    assert provider._state_implausible("default")
    assert provider.scrape(account) is scraped

    _write_state(provider, GOOD_WINDOW)
    assert not provider._state_implausible("default")
    assert isinstance(provider.scrape(account), ScrapeSkip)


def test_decide_source_implausible_retry_floor() -> None:
    kw = dict(now=NOW, jsonl_ts=NOW - _min(300), known_resets=[], state_implausible=True)
    assert decide_source(last_tmux_at=NOW - _min(12), **kw).action == "scrape"
    # ...but not in a tight loop: a scrape 3 min ago is respected.
    assert decide_source(last_tmux_at=NOW - _min(3), **kw).action == "skip"
    kw["state_implausible"] = False
    assert decide_source(last_tmux_at=NOW - _min(12), **kw).action == "skip"


# ── CLI: `refresh` ──────────────────────────────────────────────────


class _RecordingProvider:
    def __init__(self, name: str, result, log: list) -> None:
        self.name, self._result, self._log = name, result, log

    def scrape(self, account, timeout: int = 90, *, force: bool = False):
        self._log.append((self.name, force))
        return self._result


class _PlainProvider:
    """A provider without a force parameter (claude, gemini, ...)."""

    def __init__(self, name: str, log: list) -> None:
        self.name, self._log = name, log

    def scrape(self, account, timeout: int = 90):
        self._log.append((self.name, None))
        return ScrapeErr("nope")


def _config(tmp_path: Path) -> Config:
    return Config(
        state_dir=tmp_path,
        db_path=tmp_path / "history.db",
        state_json=tmp_path / "state.json",
        providers={
            "codex": ProviderConfig("codex", accounts=[AccountConfig(name="default")]),
            "claude": ProviderConfig("claude", accounts=[AccountConfig(name="personal")]),
        },
    )


def test_refresh_global_provider_flag_filters_and_forces(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    calls: list = []
    err = ScrapeErr("reset-unparsed: week")
    fakes = {"codex": _RecordingProvider("codex", err, calls), "claude": _PlainProvider("claude", calls)}
    monkeypatch.setattr("ai_quota.scheduler._make_provider", lambda name, accts: fakes[name])

    # Seed a good value: a failed scrape must leave it untouched.
    storage = Storage(tmp_path / "history.db", tmp_path / "state.json")
    storage.write_state_json({"providers": {"codex": {"accounts": {"default": {"windows": {"week": GOOD_WINDOW}}}}}})
    before = (tmp_path / "state.json").read_text()

    args = cli._build_parser().parse_args(["--provider", "codex", "refresh"])
    cli._cmd_refresh(args, _config(tmp_path))
    assert calls == [("codex", True)]  # claude not scraped; codex got force=True
    assert "error: reset-unparsed: week" in capsys.readouterr().out
    assert (tmp_path / "state.json").read_text() == before


def test_refresh_subcommand_provider_flag_and_plain_provider(tmp_path: Path, monkeypatch) -> None:
    calls: list = []
    fakes = {"codex": _RecordingProvider("codex", ScrapeErr("x"), calls), "claude": _PlainProvider("claude", calls)}
    monkeypatch.setattr("ai_quota.scheduler._make_provider", lambda name, accts: fakes[name])
    cli._cmd_refresh(cli._build_parser().parse_args(["refresh", "--provider", "claude"]), _config(tmp_path))
    assert calls == [("claude", None)]  # provider without `force` is still called the old way
