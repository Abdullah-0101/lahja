from __future__ import annotations

from datetime import date

import pytest

from lahja.booking import SqlCalendar, build_calendar

# Sunday 4 October 2026 — a fixed "today" so tests never depend on the real date.
TODAY = date(2026, 10, 4)


@pytest.fixture
def calendar() -> SqlCalendar:
    return build_calendar("sqlite://", first_day=TODAY, horizon_days=14)
