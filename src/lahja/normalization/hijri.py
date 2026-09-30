"""Hijri (Umm al-Qura) <-> Gregorian conversion and Arabic month names."""

from __future__ import annotations

from datetime import date

from hijridate import Gregorian, Hijri

HIJRI_MONTHS_AR = (
    "محرم", "صفر", "ربيع الأول", "ربيع الآخر", "جمادى الأولى", "جمادى الآخرة",
    "رجب", "شعبان", "رمضان", "شوال", "ذو القعدة", "ذو الحجة",
)  # fmt: skip

# Normalized spellings -> month number. Longest names are matched first by callers.
HIJRI_MONTH_ALIASES: dict[str, int] = {
    "محرم": 1, "صفر": 2,
    "ربيع الاول": 3, "ربيع اول": 3,
    "ربيع الاخر": 4, "ربيع الثاني": 4, "ربيع ثاني": 4,
    "جمادي الاولي": 5, "جمادي الاول": 5,
    "جمادي الاخره": 6, "جمادي الاخر": 6, "جمادي الثانيه": 6, "جمادي الثاني": 6,
    "رجب": 7, "شعبان": 8, "رمضان": 9, "شوال": 10,
    "ذو القعده": 11, "ذي القعده": 11, "ذو الحجه": 12, "ذي الحجه": 12,
}  # fmt: skip


def to_hijri(day: date) -> tuple[int, int, int]:
    h = Gregorian(day.year, day.month, day.day).to_hijri()
    return h.year, h.month, h.day


def from_hijri(year: int, month: int, day: int) -> date:
    """Gregorian date for a Hijri date; raises ValueError if it does not exist."""
    g = Hijri(year, month, day).to_gregorian()
    return date(g.year, g.month, g.day)


def next_hijri_occurrence(month: int, day: int, today: date) -> date:
    """The first Gregorian date on or after `today` that falls on Hijri `day`/`month`."""
    year = to_hijri(today)[0]
    for candidate_year in (year, year + 1):
        try:
            result = from_hijri(candidate_year, month, day)
        except ValueError:
            continue
        if result >= today:
            return result
    raise ValueError(f"no upcoming Hijri date for {day}/{month}")


def format_hijri(day: date) -> str:
    """ "٢٣ ربيع الآخر ١٤٤٨ هـ" style string with ASCII digits."""
    year, month, dom = to_hijri(day)
    return f"{dom} {HIJRI_MONTHS_AR[month - 1]} {year} هـ"
