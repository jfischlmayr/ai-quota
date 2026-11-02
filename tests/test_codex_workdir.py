"""Per-account codex start folder (config `workdir`) and trust prompts without numbered rows.

Story (2026-11, mectec): the daemon runs in $HOME, where codex asks the mectec account to trust
the folder; ai-quota never answers that prompt (codex-trust-required). The operator approved one
empty folder for mectec only. Pinned here:

* only the account that has `workdir` starts there; default keeps the daemon's cwd (no `-c`);
* a configured folder that is missing, a file, behind a symlink, foreign or group/world-writable
  fails the scrape before codex starts, never a silent fallback to $HOME;
* a trust prompt still gets no key inside that folder, and also when its rows are not numbered
  (it used to look like a ready composer and got "/status" + Enter).
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from ai_quota.config import load_config
from ai_quota.providers import codex
from ai_quota.providers.base import ScrapeErr, ScrapeOk
from ai_quota.providers.codex import TRUST_REQUIRED, CodexProvider, check_workdir
from ai_quota.tmux import Session
from tests.scrape_helpers import FakeSession, fast_sleep, fx

# A trust prompt whose rows carry no "1." / "2.": the cursor row looks like a composer line.
TRUST_UNNUMBERED = (
    "  Do you trust the contents of this directory? Working with untrusted contents comes with\n"
    "  higher risk of prompt injection.\n"
    "› Yes, continue\n"
    "  No, quit\n"
)
TRUST_FOLDER_UNNUMBERED = (
    "  Trust this folder? Your trust decision will be saved.\n"
    "› Trust and continue\n"
    "  Quit\n"
)


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    fast_sleep(monkeypatch)


def _status_after_enter(sess: FakeSession, key: str) -> str:
    if key == "Enter" and "/status" in sess.texts:
        return fx("codex_status_0162.txt")
    return sess.screen


def _workdir(tmp_path: Path) -> Path:
    d = tmp_path / "scrape-workdirs" / "mectec"
    d.mkdir(parents=True)
    d.chmod(0o700)
    return d


def _two_accounts(tmp_path: Path, workdir: str) -> CodexProvider:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "[providers.codex]\n"
        "accounts = [\n"
        '  { name = "default" },\n'
        f'  {{ name = "mectec", home = "{tmp_path / "codex-mectec"}", workdir = "{workdir}" }},\n'
        "]\n"
    )
    cfg = load_config(cfg_file)
    return CodexProvider(
        cfg.providers["codex"].accounts,
        state_dir=tmp_path / "state",
        state_json_path=tmp_path / "state" / "state.json",
    )


def _install(monkeypatch: pytest.MonkeyPatch, make_sess) -> list[dict]:
    """Fake tmux_session; records env and cwd of every start. *make_sess* builds one session."""
    calls: list[dict] = []

    @contextmanager
    def _fake_tmux_session(command, *, env=None, cwd=None, **kw):
        calls.append({"env": dict(env or {}), "cwd": cwd})
        yield make_sess()

    monkeypatch.setattr(codex, "tmux_session", _fake_tmux_session)
    return calls


def _account(provider: CodexProvider, name: str):
    return next(a for a in provider.accounts() if a.name == name)


# ── config + account separation ─────────────────────────────────────


def test_config_sets_workdir_only_for_the_account_that_has_it(tmp_path: Path) -> None:
    provider = _two_accounts(tmp_path, "~/.config/ai-quota/scrape-workdirs/mectec")
    default, mectec = _account(provider, "default"), _account(provider, "mectec")
    assert "workdir" not in default.extra and default.env == {}
    assert mectec.extra["workdir"] == os.path.expanduser("~/.config/ai-quota/scrape-workdirs/mectec")
    assert mectec.env == {"CODEX_HOME": str(tmp_path / "codex-mectec")}


def test_each_account_starts_in_its_own_folder_with_its_own_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODEX_HOME", raising=False)
    wd = _workdir(tmp_path)
    provider = _two_accounts(tmp_path, str(wd))
    calls = _install(
        monkeypatch, lambda: FakeSession(fx("codex_composer_0162.txt"), _status_after_enter)
    )
    assert isinstance(provider.scrape(_account(provider, "default"), timeout=2, force=True), ScrapeOk)
    assert isinstance(provider.scrape(_account(provider, "mectec"), timeout=2, force=True), ScrapeOk)
    assert calls == [
        {"env": {"CODEX_HOME": str(Path("~/.codex").expanduser())}, "cwd": None},
        {"env": {"CODEX_HOME": str(tmp_path / "codex-mectec")}, "cwd": str(wd)},
    ]


def test_tmux_gets_start_directory_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[tuple] = []
    monkeypatch.setattr("ai_quota.tmux._run", lambda *a, **k: runs.append(a))
    Session("codex", env={"CODEX_HOME": "/h"}).start()
    Session("codex", env={"CODEX_HOME": "/h"}, cwd="/w/mectec").start()
    assert "-c" not in runs[0]
    i = runs[1].index("-c")
    assert runs[1][i + 1] == "/w/mectec"
    assert runs[1][-1] == "codex"  # the command stays last; -c is an option, not shell text


# ── unsafe folder: fail before codex starts ─────────────────────────


def _bad_folders(tmp_path: Path) -> dict[str, str]:
    good = _workdir(tmp_path)
    afile = tmp_path / "afile"
    afile.write_text("")
    link = tmp_path / "link"
    link.symlink_to(good)
    link_parent = tmp_path / "link-parent"
    link_parent.symlink_to(good.parent)
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    group = tmp_path / "group"
    group.mkdir()
    group.chmod(0o770)
    return {
        "missing": str(tmp_path / "nope"),
        "file": str(afile),
        "symlink": str(link),
        "symlink-parent": str(link_parent / "mectec"),
        "world-writable": str(shared),
        "group-writable": str(group),
        "relative": "scrape-workdirs/mectec",
        "dotdot": str(good / ".." / "mectec"),
        "trailing-slash": str(good) + "/",
    }


@pytest.mark.parametrize(
    "kind",
    ["missing", "file", "symlink", "symlink-parent", "world-writable", "group-writable", "relative", "dotdot",
     "trailing-slash"],
)
def test_unsafe_workdir_fails_without_starting_codex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bad = _bad_folders(tmp_path)[kind]
    provider = _two_accounts(tmp_path, bad)
    calls = _install(monkeypatch, lambda: pytest.fail("codex started in an unsafe folder"))
    result = provider.scrape(_account(provider, "mectec"), timeout=2, force=True)
    assert isinstance(result, ScrapeErr)
    assert result.reason.startswith("codex-workdir-invalid: ")
    assert calls == []
    assert provider._read_tmux_marker("mectec") is None


def test_foreign_owner_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wd = _workdir(tmp_path)
    assert check_workdir(str(wd)) is None
    monkeypatch.setattr(codex.os, "getuid", lambda: os.stat(wd).st_uid + 1)
    assert "wrong owner" in (check_workdir(str(wd)) or "")


def test_unsafe_mectec_folder_does_not_touch_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _two_accounts(tmp_path, str(tmp_path / "nope"))
    calls = _install(
        monkeypatch, lambda: FakeSession(fx("codex_composer_0162.txt"), _status_after_enter)
    )
    assert isinstance(provider.scrape(_account(provider, "mectec"), timeout=2, force=True), ScrapeErr)
    assert isinstance(provider.scrape(_account(provider, "default"), timeout=2, force=True), ScrapeOk)
    assert [c["cwd"] for c in calls] == [None]


# ── trust prompt: never answered, also in the folder and without numbers ──


@pytest.mark.parametrize(
    "screen",
    [fx("codex_trust_folder.txt"), TRUST_UNNUMBERED, TRUST_FOLDER_UNNUMBERED],
    ids=["numbered", "unnumbered-contents", "unnumbered-folder"],
)
def test_startup_trust_prompt_in_workdir_gets_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, screen: str
) -> None:
    provider = _two_accounts(tmp_path, str(_workdir(tmp_path)))
    sessions: list[FakeSession] = []
    _install(monkeypatch, lambda: sessions.append(FakeSession(screen)) or sessions[-1])
    result = provider.scrape(_account(provider, "mectec"), timeout=2, force=True)
    assert isinstance(result, ScrapeErr) and result.reason == TRUST_REQUIRED
    assert sessions[0].keys == [] and sessions[0].texts == []


@pytest.mark.parametrize(
    "screen", [TRUST_UNNUMBERED, TRUST_FOLDER_UNNUMBERED], ids=["contents", "folder"]
)
def test_late_unnumbered_trust_prompt_gets_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, screen: str
) -> None:
    provider = _two_accounts(tmp_path, str(_workdir(tmp_path)))
    sess = FakeSession(fx("codex_composer_0162.txt"))
    real_send_text = sess.send_text

    def send_text(text: str) -> None:
        real_send_text(text)
        sess.screen = screen

    sess.send_text = send_text
    _install(monkeypatch, lambda: sess)
    result = provider.scrape(_account(provider, "mectec"), timeout=2, force=True)
    assert isinstance(result, ScrapeErr) and result.reason == TRUST_REQUIRED
    assert sess.keys == []
    assert sess.texts == ["/status"]
