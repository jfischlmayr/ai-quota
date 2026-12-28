from datetime import datetime
from pathlib import Path

from ai_quota.providers.claude import _parse_usage_tab, _try_parse_reset

FIXTURES = Path(__file__).parent / "fixtures"


def test_session_time_progress() -> None:
    now = datetime(2026, 12, 14, 21, 39)
    for elapsed in ["19m", "1h 19m", "1h", "3h40m"]:
        label = f"2:20am (Europe/Vienna) · {elapsed} of 5h"
        assert _try_parse_reset(label, now=now) == datetime(2026, 12, 15, 2, 20)
    assert _try_parse_reset("2:20am · not a time of 5h", now=now) is None


def test_weekly_reset_with_explicit_year() -> None:
    """Across New Year the row reads 'Resets Jan 3, 2027, 6am (Europe/Vienna) · day 2 of 7'.
    The year made the reset unparsable and every scrape was rejected (reset-unparsed: week)."""
    text = (FIXTURES / "claude_usage_year_in_reset_20261228.txt").read_text()
    windows = {w.key: w for w in _parse_usage_tab(text)}
    assert windows["week"].percent_used == 8
    assert windows["week"].resets_at == datetime(2027, 1, 3, 6, 0)
    assert windows["week-fable"].resets_at == datetime(2027, 1, 3, 6, 0)


def test_explicit_year_wins_over_the_inferred_one() -> None:
    now = datetime(2026, 12, 28, 20, 0)
    assert _try_parse_reset("Jan 3, 2027, 6:30am", now=now) == datetime(2027, 1, 3, 6, 30)
    assert _try_parse_reset("Jan 3, 2028, 6am", now=now) == datetime(2028, 1, 3, 6, 0)
    assert _try_parse_reset("Jan 3, 6am", now=now) == datetime(2027, 1, 3, 6, 0)
