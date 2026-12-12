"""Golden-file parser tests for each provider.

Tests the PARSING logic only -- no tmux interaction needed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from datetime import datetime

from ai_quota.panel import format_reset_display
from ai_quota.providers.antigravity import _parse_refresh_delta, _parse_usage_panel
from ai_quota.providers.claude import (
    _parse_usage_tab,
    _trust_accept_selected,
    _try_parse_reset,
)
from ai_quota.providers.codex import _PANEL_READY_RE as codex_panel_ready_re
from ai_quota.providers.codex import _parse_status as codex_parse_status
from ai_quota.providers.gemini import _parse_stats as gemini_parse_stats
from ai_quota.providers.gemini import _parse_status_bar as gemini_parse_status_bar

FIXTURES = Path(__file__).resolve().parent / "fixtures"


# ── Claude ──────────────────────────────────────────────────────────


@pytest.fixture()
def claude_fixture_text() -> str:
    return (FIXTURES / "claude_usage_tab.txt").read_text()


def test_claude_parse_session(claude_fixture_text: str) -> None:
    windows = _parse_usage_tab(claude_fixture_text)
    by_key = {w.key: w for w in windows}
    assert "session" in by_key
    assert by_key["session"].percent_used == 42


def test_claude_parse_week(claude_fixture_text: str) -> None:
    windows = _parse_usage_tab(claude_fixture_text)
    by_key = {w.key: w for w in windows}
    assert "week" in by_key
    assert by_key["week"].percent_used == 18


def test_claude_parse_week_sonnet(claude_fixture_text: str) -> None:
    windows = _parse_usage_tab(claude_fixture_text)
    by_key = {w.key: w for w in windows}
    assert "week-sonnet" in by_key
    assert by_key["week-sonnet"].percent_used == 12


def test_claude_parse_all_keys(claude_fixture_text: str) -> None:
    windows = _parse_usage_tab(claude_fixture_text)
    keys = {w.key for w in windows}
    assert keys == {"session", "week", "week-sonnet"}


def test_claude_parse_resets_at(claude_fixture_text: str) -> None:
    """The week and week-sonnet windows should have parsed resets_at dates."""
    windows = _parse_usage_tab(claude_fixture_text)
    by_key = {w.key: w for w in windows}
    # "Resets 2026-05-23" should parse to a datetime.
    assert by_key["week"].resets_at is not None
    assert by_key["week"].resets_at.year == 2026
    assert by_key["week"].resets_at.month == 5
    assert by_key["week"].resets_at.day == 23

    assert by_key["week-sonnet"].resets_at is not None
    assert by_key["week-sonnet"].resets_at.day == 23


# ── Claude: new /usage layout with per-model weekly breakdown ──────────
# Claude Code's /usage panel now lists per-model weekly sub-limits (e.g.
# "Current week (Fable)") under a "What's contributing to your limits usage?"
# section, in addition to the aggregate "Current week (all models)" total.
# The per-model lines must NOT be classified as the canonical "week" window
# (they were clobbering the real weekly value with a 0% per-model reading).


@pytest.fixture()
def claude_permodel_text() -> str:
    return (FIXTURES / "claude_usage_tab_permodel.txt").read_text()


def test_claude_permodel_week_is_all_models(claude_permodel_text: str) -> None:
    windows = _parse_usage_tab(claude_permodel_text)
    by_key = {w.key: w for w in windows}
    assert "week" in by_key
    # The aggregate "all models" total wins the "week" key, NOT the 0% Fable line.
    assert by_key["week"].label == "Current week (all models)"
    assert by_key["week"].percent_used == 8


def test_claude_permodel_week_keeps_reset(claude_permodel_text: str) -> None:
    windows = _parse_usage_tab(claude_permodel_text)
    by_key = {w.key: w for w in windows}
    assert by_key["week"].resets_at is not None
    assert by_key["week"].resets_at.month == 7
    assert by_key["week"].resets_at.day == 8


def test_claude_permodel_dropped_not_week(claude_permodel_text: str) -> None:
    windows = _parse_usage_tab(claude_permodel_text)
    # No window carries the per-model breakdown under the canonical "week" key.
    assert not any(
        w.key == "week" and w.label == "Current week (Fable)" for w in windows
    )
    # Session still parses correctly alongside.
    by_key = {w.key: w for w in windows}
    assert by_key["session"].percent_used == 38


def test_claude_parse_reset_current_formats() -> None:
    """Claude's current /usage reset strings (month+clock, time-only, tz suffix)."""
    now = datetime(2026, 6, 29, 12, 0)

    # Weekly: "Jul 1, 4pm (Europe/Vienna)" -> month/day + 24h clock, tz dropped.
    weekly = _try_parse_reset("Jul 1, 4pm (Europe/Vienna)", now=now)
    assert weekly == datetime(2026, 7, 1, 16, 0)

    # Session time-only "9pm" later today.
    assert _try_parse_reset("9pm (Europe/Vienna)", now=now) == datetime(2026, 6, 29, 21, 0)
    # Time-only already passed today -> rolls to tomorrow.
    assert _try_parse_reset("4am (Europe/Vienna)", now=now) == datetime(2026, 6, 30, 4, 0)

    # Back-compat: ISO date and relative hint still parse.
    assert _try_parse_reset("2026-05-23", now=now) == datetime(2026, 5, 23, 0, 0)
    assert _try_parse_reset("in ~3h", now=now) == datetime(2026, 6, 29, 15, 0)

    # Unparseable -> None.
    assert _try_parse_reset("sometime soon", now=now) is None


def test_claude_parse_reset_year_rollover() -> None:
    """A month/day that already passed this year resolves to next year."""
    now = datetime(2026, 12, 15, 12, 0)
    assert _try_parse_reset("Jan 2, 9am", now=now) == datetime(2027, 1, 2, 9, 0)


def test_format_reset_display() -> None:
    """ISO reset timestamps render as short 'Mon D, HH:MM' labels (no seconds)."""
    assert format_reset_display("2026-07-01T16:00:00") == "Jul 1, 16:00"
    assert format_reset_display("2026-06-29T21:37:00") == "Jun 29, 21:37"
    assert format_reset_display("") == ""
    assert format_reset_display(None) == ""
    # Unparseable input falls back to a trimmed string, never raises.
    assert format_reset_display("garbage") == "garbage"


def test_antigravity_refresh_delta() -> None:
    """Antigravity's relative 'refreshes in Xh Ym' converts to an absolute time."""
    now = datetime(2026, 6, 29, 21, 0)
    assert _parse_refresh_delta("122h 36m", now=now) == datetime(2026, 7, 4, 23, 36)
    assert _parse_refresh_delta("37m", now=now) == datetime(2026, 6, 29, 21, 37)
    assert _parse_refresh_delta("2d 3h", now=now) == datetime(2026, 7, 2, 0, 0)
    assert _parse_refresh_delta("", now=now) is None
    assert _parse_refresh_delta("soon", now=now) is None


# Realistic agy `/usage` "Models & Quota" panel: the shown percentage is REMAINING,
# and the Claude/GPT 5h row is disabled after hitting the weekly limit.
_AGY_PANEL = """\
  Models & Quota

  GEMINI MODELS
    Weekly Limit
      72% remaining · Refreshes in 122h 36m
    Five Hour Limit
      45% remaining · Refreshes in 4h 40m

  CLAUDE AND GPT MODELS
    Weekly Limit
      10% remaining · Refreshes in 90h 12m
    Five Hour Limit
      Disabled: hit your weekly limit
"""


def test_antigravity_percent_used_is_100_minus_remaining() -> None:
    """The panel shows % REMAINING; stored percent_used must be 100 - remaining."""
    windows = _parse_usage_panel(_AGY_PANEL)
    by_key = {w.key: w for w in windows}

    # Two independent remaining values must invert correctly.
    assert by_key["gemini-weekly"].percent_used == 28  # 72% remaining
    assert by_key["gemini-5h"].percent_used == 55  # 45% remaining
    assert by_key["claude-gpt-weekly"].percent_used == 90  # 10% remaining


def test_antigravity_weekly_limit_hit_counts_as_full() -> None:
    """A 'Disabled: hit your weekly limit' 5h row means fully used (100%)."""
    windows = _parse_usage_panel(_AGY_PANEL)
    by_key = {w.key: w for w in windows}
    assert by_key["claude-gpt-5h"].percent_used == 100


def test_antigravity_panel_all_keys() -> None:
    windows = _parse_usage_panel(_AGY_PANEL)
    keys = {w.key for w in windows}
    assert keys == {"gemini-weekly", "gemini-5h", "claude-gpt-weekly", "claude-gpt-5h"}


# ── Codex ───────────────────────────────────────────────────────────


@pytest.fixture()
def codex_fixture_text() -> str:
    return (FIXTURES / "codex_status.txt").read_text()


def test_codex_parse_5h(codex_fixture_text: str) -> None:
    windows = codex_parse_status(codex_fixture_text)
    assert windows is not None
    by_key = {w.key: w for w in windows}
    assert "5h" in by_key
    # 65% left → 35% used
    assert by_key["5h"].percent_used == 35


def test_codex_parse_week(codex_fixture_text: str) -> None:
    windows = codex_parse_status(codex_fixture_text)
    assert windows is not None
    by_key = {w.key: w for w in windows}
    assert "week" in by_key
    # 78% left → 22% used
    assert by_key["week"].percent_used == 22


def test_codex_parse_model_subsection(codex_fixture_text: str) -> None:
    """Model sub-section windows get a slugified model suffix in the key."""
    windows = codex_parse_status(codex_fixture_text)
    assert windows is not None
    by_key = {w.key: w for w in windows}
    assert "5h-gpt-5-3-codex-spark" in by_key
    assert by_key["5h-gpt-5-3-codex-spark"].percent_used == 0  # 100% left
    assert "week-gpt-5-3-codex-spark" in by_key
    assert by_key["week-gpt-5-3-codex-spark"].percent_used == 8  # 92% left


def test_codex_parse_all_keys(codex_fixture_text: str) -> None:
    windows = codex_parse_status(codex_fixture_text)
    assert windows is not None
    keys = {w.key for w in windows}
    assert keys == {"5h", "week", "5h-gpt-5-3-codex-spark", "week-gpt-5-3-codex-spark"}


def test_codex_parse_labels(codex_fixture_text: str) -> None:
    """Labels carry window + model so no two rows read identically.

    Account-wide 5h/week read '<window> · all models'; the Spark sublimits
    prefix the model name (which otherwise lived only in the key).
    """
    windows = codex_parse_status(codex_fixture_text)
    assert windows is not None
    by_key = {w.key: w for w in windows}
    assert by_key["5h"].label == "5h · all models"
    assert by_key["week"].label == "Weekly · all models"
    assert by_key["5h-gpt-5-3-codex-spark"].label == "GPT-5.3-Codex-Spark · 5h"
    assert by_key["week-gpt-5-3-codex-spark"].label == "GPT-5.3-Codex-Spark · Weekly"


def test_codex_parse_resets_at(codex_fixture_text: str) -> None:
    """Reset times in 'HH:MM on DD Mon' format should be parsed."""
    windows = codex_parse_status(codex_fixture_text)
    assert windows is not None
    by_key = {w.key: w for w in windows}
    assert by_key["5h"].resets_at is not None
    assert by_key["5h"].resets_at.day == 19
    assert by_key["5h"].resets_at.month == 5
    assert by_key["week"].resets_at is not None
    assert by_key["week"].resets_at.day == 24


# ── Codex (Panel-Erkennung — codex-cli 0.154 Regression) ────────────


@pytest.fixture()
def codex_popup_0154() -> str:
    """Was auf dem Schirm steht, NACHDEM "/status" getippt, aber BEVOR Enter gedrueckt wurde."""
    return (FIXTURES / "codex_slash_popup_0154.txt").read_text()


@pytest.fixture()
def codex_panel_0154() -> str:
    return (FIXTURES / "codex_status_0154.txt").read_text()


def _panel_ready(text: str) -> bool:
    """Exakt so, wie Session.wait_for() das Muster benutzt: neu kompiliert mit re.DOTALL."""
    return bool(re.compile(codex_panel_ready_re.pattern, re.DOTALL).search(text))


def test_codex_panel_regex_ignores_the_slash_autocomplete(codex_popup_0154: str) -> None:
    """Das Autocomplete-Popup darf NICHT als offenes Panel durchgehen.

    Genau daran ist der Scraper ab codex-cli 0.154 gestorben: die Popup-Zeile
    "/status  show current session configuration and token usage" enthaelt "usage", das alte
    Muster matchte darauf, wait_for() kam sofort zurueck und die Enter-Retry-Schleife brach nach
    dem ersten Enter ab — den das Autocomplete schluckt. Das Panel ging nie auf, der letzte Wert
    fror vier Tage lang ein und das Quota-Gate parkte auf einer Zahl von vorgestern.
    """
    assert "token usage" in codex_popup_0154, "Fixture soll genau die Popup-Zeile enthalten"
    assert not _panel_ready(codex_popup_0154)


def test_codex_panel_regex_ignores_the_status_line(codex_panel_0154: str) -> None:
    """Die Status-Zeile am unteren Rand traegt bei aktivem [tui].status_line selbst ein Limit
    ("weekly 100% left") und ist schon VOR dem Panel da — ein Prozent-Muster allein taugt also
    nicht als Panel-Erkennung."""
    status_line = [ln for ln in codex_panel_0154.splitlines() if "Context" in ln and "%" in ln]
    assert status_line, "Fixture soll die Status-Zeile enthalten"
    assert not _panel_ready("\n".join(status_line))


def test_codex_panel_regex_matches_every_known_panel_format(codex_panel_0154: str) -> None:
    """Alle drei realen /status-Formate muessen weiterhin als 'Panel offen' gelten."""
    for name in ("codex_status.txt", "codex_status_boxed.txt", "codex_status_0154.txt"):
        assert _panel_ready((FIXTURES / name).read_text()), name


def test_codex_parse_0154_panel(codex_panel_0154: str) -> None:
    """Der 0.154-Panelinhalt parst korrekt — inklusive "100% left" → 0 % used.

    Und die Status-Zeile darf kein Geisterfenster erzeugen: sie traegt ein Prozent, aber kein
    klassifizierbares Label.
    """
    windows = codex_parse_status(codex_panel_0154)
    assert windows is not None
    by_key = {w.key: w for w in windows}
    assert set(by_key) == {"week", "5h-gpt-5-3-codex-spark", "week-gpt-5-3-codex-spark"}
    assert by_key["week"].percent_used == 0  # 100% left
    assert by_key["week"].resets_at is not None
    assert (by_key["week"].resets_at.day, by_key["week"].resets_at.month) == (21, 9)


def test_codex_popup_alone_parses_to_nothing(codex_popup_0154: str) -> None:
    """Ohne Panel gibt es keine Fenster — der Scraper darf aus dem Popup nichts ableiten."""
    assert codex_parse_status(codex_popup_0154) is None


# ── Codex (boxed /status — real codex-cli 0.142.5 format) ────────────


@pytest.fixture()
def codex_boxed_text() -> str:
    return (FIXTURES / "codex_status_boxed.txt").read_text()


def test_codex_boxed_parse_account_limits(codex_boxed_text: str) -> None:
    """Account-level 5h/week must survive the box borders (│) around each line."""
    windows = codex_parse_status(codex_boxed_text)
    assert windows is not None
    by_key = {w.key: w for w in windows}
    assert by_key["5h"].percent_used == 22  # 78% left
    assert by_key["week"].percent_used == 71  # 29% left


def test_codex_boxed_model_subsection_not_clobbered(codex_boxed_text: str) -> None:
    """Boxed model header must still be detected so sub-limits get a suffixed key
    and do NOT overwrite the account-level 5h/week windows."""
    windows = codex_parse_status(codex_boxed_text)
    assert windows is not None
    keys = {w.key for w in windows}
    assert keys == {
        "5h",
        "week",
        "5h-gpt-5-3-codex-spark",
        "week-gpt-5-3-codex-spark",
    }
    by_key = {w.key: w for w in windows}
    assert by_key["5h-gpt-5-3-codex-spark"].percent_used == 0  # 100% left
    assert by_key["week-gpt-5-3-codex-spark"].percent_used == 5  # 95% left


def test_codex_boxed_time_only_reset(codex_boxed_text: str) -> None:
    """5h reset '(resets 18:56)' has no date — should resolve to a real timestamp."""
    windows = codex_parse_status(codex_boxed_text)
    assert windows is not None
    by_key = {w.key: w for w in windows}
    assert by_key["5h"].resets_at is not None
    assert by_key["5h"].resets_at.hour == 18
    assert by_key["5h"].resets_at.minute == 56
    # Weekly still uses the 'HH:MM on DD Mon' form.
    assert by_key["week"].resets_at is not None
    assert by_key["week"].resets_at.day == 7


# ── Gemini ──────────────────────────────────────────────────────────


@pytest.fixture()
def gemini_fixture_text() -> str:
    return (FIXTURES / "gemini_stats.txt").read_text()


def test_gemini_parse_daily_requests_pro(gemini_fixture_text: str) -> None:
    windows = gemini_parse_stats(gemini_fixture_text, plan="ai-pro")
    by_key = {w.key: w for w in windows}
    assert "daily-requests-pro" in by_key
    # 450 / 1500 = 30%
    assert by_key["daily-requests-pro"].percent_used == 30


def test_gemini_parse_daily_requests_flash(gemini_fixture_text: str) -> None:
    windows = gemini_parse_stats(gemini_fixture_text, plan="ai-pro")
    by_key = {w.key: w for w in windows}
    assert "daily-requests-flash" in by_key
    # 120 / 1500 = 8%
    assert by_key["daily-requests-flash"].percent_used == 8


def test_gemini_parse_session_tokens(gemini_fixture_text: str) -> None:
    windows = gemini_parse_stats(gemini_fixture_text, plan="ai-pro")
    by_key = {w.key: w for w in windows}
    assert "session-tokens" in by_key
    # Session tokens are informational -- always 0% (no hard cap).
    assert by_key["session-tokens"].percent_used == 0
    # The label should contain the raw token count.
    assert "102,260" in by_key["session-tokens"].label


def test_gemini_parse_all_keys(gemini_fixture_text: str) -> None:
    windows = gemini_parse_stats(gemini_fixture_text, plan="ai-pro")
    keys = {w.key for w in windows}
    assert keys == {"daily-requests-pro", "daily-requests-flash", "session-tokens"}


def test_gemini_different_plan_changes_percent(gemini_fixture_text: str) -> None:
    """With a free plan (limit 1000) the Pro percentage should be higher."""
    windows = gemini_parse_stats(gemini_fixture_text, plan="free")
    by_key = {w.key: w for w in windows}
    # 450 / 1000 = 45%
    assert by_key["daily-requests-pro"].percent_used == 45


# ── Gemini status bar ──────────────────────────────────────────────


@pytest.fixture()
def gemini_status_bar_text() -> str:
    return (FIXTURES / "gemini_status_bar.txt").read_text()


def test_gemini_status_bar_parse(gemini_status_bar_text: str) -> None:
    windows = gemini_parse_status_bar(gemini_status_bar_text)
    assert len(windows) == 1
    assert windows[0].key == "daily-quota"
    assert windows[0].percent_used == 42


def test_gemini_status_bar_no_data() -> None:
    windows = gemini_parse_status_bar("some random text with no percentage")
    assert windows == []


# --- folder-trust menu selection -------------------------------------------
# Claude Code >= 2.1.x pre-highlights "No, exit"; pressing Enter there exits the
# CLI and kills the tmux session, which surfaced as an opaque send-keys failure.

_TRUST_DEFAULT = """ Quick safety check: Is this a project you created or one you trust?

 \u276f No, exit
   Yes, I trust this folder
"""

_TRUST_MOVED = """ Quick safety check: Is this a project you created or one you trust?

   No, exit
 \u276f Yes, I trust this folder
"""


def test_trust_accept_not_selected_by_default() -> None:
    assert _trust_accept_selected(_TRUST_DEFAULT) is False


def test_trust_accept_selected_after_move() -> None:
    assert _trust_accept_selected(_TRUST_MOVED) is True


def test_trust_accept_selected_ignores_ansi() -> None:
    coloured = _TRUST_MOVED.replace(
        "\u276f Yes", "\x1b[1m\u276f\x1b[0m Yes"
    )
    assert _trust_accept_selected(coloured) is True


# ── Claude: "· day N of 7" suffix on the weekly reset line (2026-12-11) ──


def test_claude_week_reset_with_day_of_week_suffix() -> None:
    """The all-models week row now reads 'Resets Dec 17, 6pm (Europe/Vienna) · day 3 of 7'.
    The suffix made the reset unparsable and every scrape was rejected (reset-unparsed: week)."""
    text = (FIXTURES / "claude_usage_day_of_week_20261212.txt").read_text()
    week = {w.key: w for w in _parse_usage_tab(text)}["week"]
    assert week.percent_used == 30
    assert week.resets_at is not None
    assert (week.resets_at.month, week.resets_at.day, week.resets_at.hour) == (12, 17, 18)


def test_claude_reset_day_suffix_variants() -> None:
    now = datetime(2026, 12, 12, 10, 0)
    for raw in (
        "Dec 17, 6pm (Europe/Vienna) · day 3 of 7",
        "Dec 17, 6pm · day 3 of 7",
        "Dec 17, 6pm (Europe/Vienna)",
    ):
        assert _try_parse_reset(raw, now=now) == datetime(2026, 12, 17, 18, 0), raw
