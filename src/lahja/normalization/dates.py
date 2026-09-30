"""Find and resolve date expressions in Saudi Arabic and English.

The Saudi week starts on Sunday. A bare weekday ("الخميس") means its next occurrence
strictly after today; "الخميس الأسبوع الجاي" means Thursday of next week.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, timedelta

from lahja.normalization.hijri import HIJRI_MONTH_ALIASES, from_hijri, next_hijri_occurrence
from lahja.normalization.numbers import number_to_words, words_to_numbers
from lahja.normalization.text import is_negated

WEEKDAY_NAMES_AR = ("الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد")
WEEKDAY_NAMES_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTH_NAMES_AR = (
    "يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
    "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر",
)  # fmt: skip

# Normalized weekday spellings, including Saudi colloquial ("الثلوث", "الربوع").
_WEEKDAYS: dict[str, int] = {
    "الاثنين": 0, "الاتنين": 0, "الثنين": 0, "monday": 0,
    "الثلاثاء": 1, "الثلاثا": 1, "الثلوث": 1, "tuesday": 1,
    "الاربعاء": 2, "الاربعا": 2, "الربوع": 2, "wednesday": 2,
    "الخميس": 3, "خميس": 3, "thursday": 3,
    "الجمعه": 4, "جمعه": 4, "friday": 4,
    "السبت": 5, "سبت": 5, "saturday": 5,
    "الاحد": 6, "الحد": 6, "sunday": 6,
}  # fmt: skip
_MONTHS: dict[str, int] = {
    "يناير": 1, "فبراير": 2, "مارس": 3, "ابريل": 4, "مايو": 5, "يونيو": 6, "يوليو": 7,
    "اغسطس": 8, "سبتمبر": 9, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}  # fmt: skip
_NEGATORS = frozenset(
    {"مو", "مب", "موب", "مهب", "مش", "ماهو", "مهو", "ليس", "not", "بدل", "بدال", "instead", "غير"}
)


@dataclass(frozen=True)
class DateMatch:
    """A resolved date expression. `end` is set for ranges such as "next week"."""

    source: str
    start: date
    end: date | None = None
    negated: bool = False
    span: tuple[int, int] = (0, 0)


def _alt(words: Iterable[str]) -> str:
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True))


_WD = _alt(_WEEKDAYS)
_MON = _alt(_MONTHS)
_HMON = _alt(HIJRI_MONTH_ALIASES)
_NEXT = r"(?:الجاي|الجايه|القادم|القادمه|الياي|اللي جاي|اللي بعده)"
# Saudi and Gulf words for "tomorrow" (normalized): بكرة، باكر، باچر (Gulf).
_TOMORROW = r"(?:بكره|بكرا|باكر|باچر|باجر)"
_NEXT_WEEK = rf"(?:(?:الاسبوع|الاسبوع اللي) {_NEXT}|next week)"
_THIS_WEEK = r"(?:هالاسبوع|هذا الاسبوع|الاسبوع هذا|this week)"
_B = r"(?<![\w])"  # word start
_E = r"(?![\w])"  # word end

Resolver = Callable[[re.Match[str], date], tuple[date, date | None] | None]


def week_start(day: date) -> date:
    """The Sunday on or before `day`."""
    return day - timedelta(days=(day.weekday() - 6) % 7)


def next_weekday(today: date, weekday: int) -> date:
    return today + timedelta(days=((weekday - today.weekday()) % 7) or 7)


def _weekday_in_week(start: date, weekday: int) -> date:
    return start + timedelta(days=(weekday - 6) % 7)


def _gregorian(day: int, month: int, year: int | None, today: date) -> date | None:
    try:
        if year is not None:
            return date(year if year > 99 else 2000 + year, month, day)
        candidate = date(today.year, month, day)
        return candidate if candidate >= today else date(today.year + 1, month, day)
    except ValueError:
        return None


def _day_of_month(day: int, today: date) -> date | None:
    for months_ahead in range(3):
        month = (today.month - 1 + months_ahead) % 12 + 1
        year = today.year + (today.month - 1 + months_ahead) // 12
        try:
            candidate = date(year, month, day)
        except ValueError:
            continue
        if candidate >= today:
            return candidate
    return None


def _hijri(m: re.Match[str], today: date) -> tuple[date, None] | None:
    day, month_name, year = int(m["d"]), m["hm"], m["y"]
    month = HIJRI_MONTH_ALIASES[month_name]
    try:
        if year:
            return from_hijri(int(year), month, day), None
        return next_hijri_occurrence(month, day, today), None
    except ValueError:
        return None


def _one(value: date | None) -> tuple[date, None] | None:
    return (value, None) if value else None


def _days(n: int) -> Resolver:
    return lambda m, t: (t + timedelta(days=n), None)


def _weekday(m: re.Match[str]) -> int:
    return _WEEKDAYS[m["wd"] or m["wd2"]]


def _next_week_day(m: re.Match[str], today: date) -> tuple[date, None]:
    return _weekday_in_week(week_start(today) + timedelta(days=7), _WEEKDAYS[m["wd"]]), None


# Ordered by priority: longer / more specific expressions first.
_PATTERNS: list[tuple[re.Pattern[str], Resolver]] = [
    (re.compile(rf"{_B}(?P<y>\d{{4}})-(?P<m>\d{{1,2}})-(?P<d>\d{{1,2}}){_E}"),
     lambda m, t: _one(_gregorian(int(m["d"]), int(m["m"]), int(m["y"]), t))),
    (re.compile(rf"{_B}(?P<d>\d{{1,2}}) (?:من )?(?P<hm>{_HMON})(?: (?P<y>1[34]\d\d))?{_E}"),
     _hijri),
    (re.compile(rf"{_B}(?P<d>\d{{1,2}})(?:st|nd|rd|th)? (?:من |of )?(?:شهر )?(?P<mon>{_MON})"
                rf"(?: (?P<y>20\d\d))?{_E}"),
     lambda m, t: _one(_gregorian(int(m["d"]), _MONTHS[m["mon"]], _int(m["y"]), t))),
    (re.compile(rf"{_B}(?P<mon>{_MON}) (?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?: (?P<y>20\d\d))?{_E}"),
     lambda m, t: _one(_gregorian(int(m["d"]), _MONTHS[m["mon"]], _int(m["y"]), t))),
    (re.compile(rf"{_B}(?P<d>\d{{1,2}}) (?:من )?شهر (?P<m>\d{{1,2}}){_E}"),
     lambda m, t: _one(_gregorian(int(m["d"]), int(m["m"]), None, t))),
    (re.compile(rf"{_B}(?P<d>\d{{1,2}})/(?P<m>\d{{1,2}})(?:/(?P<y>\d{{2,4}}))?{_E}"),
     lambda m, t: _one(_gregorian(int(m["d"]), int(m["m"]), _int(m["y"]), t))),
    (re.compile(rf"{_B}(?:(?:بعد|عقب) {_TOMORROW}|(?:the )?day after tomorrow){_E}"), _days(2)),
    (re.compile(rf"{_B}(?:بعد|عقب|in) (?P<n>\d{{1,2}}) (?:ايام|يوم|days?){_E}"),
     lambda m, t: (t + timedelta(days=int(m["n"])), None)),
    (re.compile(rf"{_B}(?:بعد|عقب) يومين{_E}"), _days(2)),
    (re.compile(rf"{_B}(?:بعد اسبوعين|in two weeks){_E}"), _days(14)),
    (re.compile(rf"{_B}(?:بعد اسبوع|in a week|in one week){_E}"), _days(7)),
    # Weekday of next week: "الخميس الاسبوع الجاي", "الاسبوع الجاي يوم الخميس", "next week thursday"
    (re.compile(rf"{_B}(?:يوم )?(?P<wd>{_WD}) (?:في |من )?{_NEXT_WEEK}{_E}"), _next_week_day),
    (re.compile(rf"{_B}{_NEXT_WEEK} (?:يوم |on )?(?P<wd>{_WD}){_E}"), _next_week_day),
    # Weekday of this week, falling back to the next occurrence if it already passed.
    (re.compile(rf"{_B}(?:(?:يوم )?(?P<wd>{_WD}) (?:هذا|ذا|هذي){_E}|this (?P<wd2>{_WD}))"),
     lambda m, t: (_this_week_day(t, _weekday(m)), None)),
    (re.compile(rf"{_B}(?:(?:يوم )?(?P<wd>{_WD})(?: {_NEXT})?|next (?P<wd2>{_WD})){_E}"),
     lambda m, t: (next_weekday(t, _weekday(m)), None)),
    (re.compile(rf"{_B}(?:{_TOMORROW}|tomorrow){_E}"), _days(1)),
    (re.compile(rf"{_B}(?:اليوم|today){_E}"), _days(0)),
    (re.compile(rf"{_B}{_NEXT_WEEK}{_E}"),
     lambda m, t: (week_start(t) + timedelta(days=7), week_start(t) + timedelta(days=11))),
    (re.compile(rf"{_B}{_THIS_WEEK}{_E}"),
     lambda m, t: (t, max(t, week_start(t) + timedelta(days=4)))),
    (re.compile(rf"{_B}(?:اخر الاسبوع|نهايه الاسبوع){_E}"),
     lambda m, t: (_this_week_day(t, 3), None)),
    (re.compile(rf"{_B}يوم (?P<d>\d{{1,2}}){_E}"),
     lambda m, t: _one(_day_of_month(int(m["d"]), t))),
]  # fmt: skip


def _int(value: str | None) -> int | None:
    return int(value) if value else None


def _this_week_day(today: date, weekday: int) -> date:
    candidate = _weekday_in_week(week_start(today), weekday)
    return candidate if candidate >= today else next_weekday(today, weekday)


def find_dates(text: str, today: date) -> list[DateMatch]:
    """All date expressions in `text`, in order of appearance."""
    norm = words_to_numbers(text)
    taken: list[tuple[int, int]] = []
    found: list[DateMatch] = []
    for pattern, resolve in _PATTERNS:
        for m in pattern.finditer(norm):
            span = m.span()
            if any(span[0] < end and start < span[1] for start, end in taken):
                continue
            resolved = resolve(m, today)
            if resolved is None:
                continue
            taken.append(span)
            start, end = resolved
            found.append(
                DateMatch(m.group(0), start, end, is_negated(norm, span[0], _NEGATORS), span)
            )
    return sorted(found, key=lambda d: d.span)


def parse_date(text: str, today: date) -> date | None:
    """The single date meant by `text` (last non-negated match), or None."""
    candidates = [d for d in find_dates(text, today) if not d.negated and d.end is None]
    return candidates[-1].start if candidates else None


def weekday_ar(day: date) -> str:
    return WEEKDAY_NAMES_AR[day.weekday()]


def format_date(day: date) -> str:
    """Display form: "الأحد 4 أكتوبر 2026"."""
    return f"{weekday_ar(day)} {day.day} {MONTH_NAMES_AR[day.month - 1]} {day.year}"


def spoken_date(day: date, today: date | None = None) -> str:
    """Speech form: "بكرة، الاثنين خمسة أكتوبر"."""
    core = f"{weekday_ar(day)} {number_to_words(day.day)} {MONTH_NAMES_AR[day.month - 1]}"
    if today is not None and day == today:
        return f"اليوم، {core}"
    if today is not None and day == today + timedelta(days=1):
        return f"بكرة، {core}"
    return f"يوم {core}"
