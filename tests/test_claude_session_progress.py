from datetime import datetime

from ai_quota.providers.claude import _try_parse_reset


def test_session_time_progress() -> None:
    now = datetime(2026, 12, 14, 21, 39)
    for elapsed in ["19m", "1h 19m", "1h", "3h40m"]:
        label = f"2:20am (Europe/Vienna) · {elapsed} of 5h"
        assert _try_parse_reset(label, now=now) == datetime(2026, 12, 15, 2, 20)
    assert _try_parse_reset("2:20am · not a time of 5h", now=now) is None
