"""Find and resolve clock times in Saudi Arabic and English; format times for speech.

A bare hour with no period word is resolved against clinic hours: 1-8 means PM,
9-11 means AM, and 12 is noon. So "الساعة أربع" is 16:00 and "الساعة عشر" is 10:00.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import time

from lahja.normalization.numbers import hour_word, number_to_words, words_to_numbers
from lahja.normalization.text import is_negated

# Normalized period words -> kind.
_PERIODS: dict[str, str] = {
    "الصبح": "am", "الصباح": "am", "صباحا": "am", "بالصباح": "am", "الفجر": "am",
    "am": "am", "a m": "am", "ص": "am", "in the morning": "am", "morning": "am",
    "الظهر": "noon", "الظهريه": "noon", "ظهرا": "noon", "noon": "noon",
    "العصر": "pm", "عصرا": "pm", "بالعصر": "pm", "afternoon": "pm", "in the afternoon": "pm",
    "المغرب": "pm", "بعد المغرب": "pm", "المسا": "pm", "المساء": "pm", "مساء": "pm", "مسا": "pm",
    "بالليل": "pm", "الليل": "pm", "ليلا": "pm", "العشا": "pm", "بعد العشا": "pm",
    "pm": "pm", "p m": "pm", "م": "pm", "evening": "pm", "in the evening": "pm", "at night": "pm",
}  # fmt: skip
# Period words that, on their own, describe a window of the day.
_WINDOWS: dict[str, tuple[time, time]] = {
    "الصبح": (time(9), time(12)), "الصباح": (time(9), time(12)), "بالصباح": (time(9), time(12)),
    "morning": (time(9), time(12)), "in the morning": (time(9), time(12)),
    "الظهر": (time(12), time(14)), "noon": (time(12), time(14)),
    "بعد الظهر": (time(13), time(17)), "afternoon": (time(15), time(18)),
    "العصر": (time(15), time(18)), "بالعصر": (time(15), time(18)),
    "in the afternoon": (time(15), time(18)),
    "المغرب": (time(18), time(20)), "بعد المغرب": (time(18), time(21)),
    "المسا": (time(18), time(21)), "المساء": (time(18), time(21)), "بالليل": (time(19), time(21)),
    "الليل": (time(19), time(21)), "evening": (time(18), time(21)),
    "in the evening": (time(18), time(21)),
}  # fmt: skip
_NEGATORS = frozenset(
    {"مو", "مب", "موب", "مهب", "مش", "ماهو", "مهو", "ليس", "not", "بدل", "بدال", "instead"}
)


@dataclass(frozen=True)
class TimeMatch:
    """A resolved time. `end` is set for windows such as "العصر" or "بعد أربع"."""

    source: str
    start: time
    end: time | None = None
    negated: bool = False
    span: tuple[int, int] = (0, 0)


def _alt(words: Iterable[str]) -> str:
    return "|".join(sorted((re.escape(w) for w in words), key=len, reverse=True))


_B = r"(?<![\w])"
_E = r"(?![\w])"
_PER = _alt(_PERIODS)
_H = r"(?P<h>\d{1,2})"
_MIN = r"(?::(?P<mm>\d{2})| (?P<mm2>[0-5]\d)(?= (?:am|pm|a m|p m)))"
_FRAC = (
    r"(?P<frac>ونص|و نص|وربع|و ربع|وثلث|و ثلث|وعشر|وخمس|الا ربع|الا ثلث"
    r"|الا (?P<minus>\d{1,2})(?: دقيقه| دقايق)?|و ?(?P<plus>\d{1,2})(?: دقيقه| دقايق)?)"
)
_SOFT_FRAC = r"(?P<frac>ونص|و نص|وربع|و ربع|وثلث|و ثلث|الا ربع|الا ثلث)"
_P = rf"(?: (?:في |ب)?(?P<per>{_PER}))"
_NOT_DURATION = r"(?! (?:يوم|ايام|اسبوع|اسبوعين|اسابيع|شهر|days?|weeks?))"

_POINT_PATTERNS = [
    # "4:30 pm", "4pm", "4 30 pm", "16:30"
    re.compile(rf"{_B}(?:الساعه |at )?{_H}(?:{_MIN})? ?(?P<per>am|pm|a m|p m){_E}"),
    # "الساعه اربع ونص العصر", "at 4 30", "الساعه 16:30"
    re.compile(rf"{_B}(?:الساعه|ساعه|at|around|حوالي) {_H}(?:{_MIN}| (?P<mm3>[0-5]\d))?"
               rf"(?: {_FRAC})?{_P}?{_E}"),
    # "اربع ونص العصر", "5 الا ربع المغرب"
    re.compile(rf"{_B}{_H}(?:{_MIN})?(?: {_FRAC})?{_P}{_E}"),
    # "اربع ونص" (a fraction is a strong enough signal)
    re.compile(rf"{_B}{_H} {_SOFT_FRAC}{_E}"),
    re.compile(rf"{_B}(?P<h>\d{{1,2}}):(?P<mm>\d{{2}}){_E}"),
    re.compile(rf"{_B}half past {_H}{_E}"),
    re.compile(rf"{_B}quarter (?P<qdir>past|to) {_H}{_E}"),
]  # fmt: skip
_BOUND_PATTERN = re.compile(
    rf"{_B}(?P<dir>بعد|قبل|after|before) (?:الساعه |ساعه )?{_H}{_NOT_DURATION}{_P}?{_E}"
)
_WINDOW_PATTERN = re.compile(rf"{_B}(?P<w>{_alt(_WINDOWS)}){_E}")


def to_24h(hour: int, minute: int, period: str | None) -> time | None:
    """Resolve a spoken 12-hour clock reading to a 24-hour `time`."""
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    if hour > 12:
        return time(hour, minute)
    if period == "am":
        hour = 0 if hour == 12 else hour
    elif period == "noon":
        hour = hour + 12 if 1 <= hour <= 5 else hour
    elif period == "pm":
        hour = hour + 12 if hour < 12 else hour
    elif 1 <= hour <= 8:  # bare hour: clinic-hours heuristic
        hour += 12
    return time(hour % 24, minute)


def _apply_fraction(hour: int, frac: str | None, m: re.Match[str]) -> tuple[int, int]:
    """(hour, minute) after "ونص" / "الا ربع" style modifiers; hour stays on the 12h dial."""
    if not frac:
        return hour, 0
    before = hour - 1 if hour > 1 else 12
    plus = {"ونص": 30, "و نص": 30, "وربع": 15, "و ربع": 15, "وثلث": 20, "و ثلث": 20, "وعشر": 10,
            "وخمس": 5}  # fmt: skip
    minus = {"الا ربع": 15, "الا ثلث": 20}
    if frac in plus:
        return hour, plus[frac]
    if frac in minus:
        return before, 60 - minus[frac]
    if m.groupdict().get("minus"):
        return before, 60 - int(m["minus"])
    return hour, int(m["plus"])


def _point(m: re.Match[str]) -> time | None:
    groups = m.groupdict()
    hour = int(m["h"])
    if groups.get("qdir"):
        hour, minute = (hour, 15) if groups["qdir"] == "past" else (hour - 1 or 12, 45)
    elif "half past" in m.group(0):
        minute = 30
    elif groups.get("mm") or groups.get("mm2") or groups.get("mm3"):
        minute = int(groups.get("mm") or groups.get("mm2") or groups["mm3"])
    else:
        hour, minute = _apply_fraction(hour, groups.get("frac"), m)
    per = groups.get("per")
    return to_24h(hour, minute, _PERIODS.get(per) if per else None)


def find_times(text: str) -> list[TimeMatch]:
    """All clock times and day-part windows in `text`, in order of appearance."""
    norm = words_to_numbers(text)
    taken: list[tuple[int, int]] = []
    found: list[TimeMatch] = []

    def add(m: re.Match[str], start: time | None, end: time | None = None) -> None:
        span = m.span()
        if start is None or any(span[0] < e and s < span[1] for s, e in taken):
            return
        taken.append(span)
        found.append(TimeMatch(m.group(0), start, end, is_negated(norm, span[0], _NEGATORS), span))

    for m in _BOUND_PATTERN.finditer(norm):
        per = m["per"]
        bound = to_24h(int(m["h"]), 0, _PERIODS.get(per) if per else None)
        if bound is not None:
            after = m["dir"] in ("بعد", "after")
            add(m, bound if after else time(9), time(21) if after else bound)
    for pattern in _POINT_PATTERNS:
        for m in pattern.finditer(norm):
            add(m, _point(m))
    for m in _WINDOW_PATTERN.finditer(norm):
        add(m, *_WINDOWS[m["w"]])
    return sorted(found, key=lambda t: t.span)


def parse_time(text: str) -> time | None:
    """The single clock time meant by `text` (last non-negated point), or None."""
    points = [t for t in find_times(text) if t.end is None and not t.negated]
    return points[-1].start if points else None


def _period_word(t: time) -> str:
    if t.hour < 12:
        return "الصبح"
    if t.hour < 15:
        return "الظهر"
    if t.hour < 18:
        return "العصر"
    if t.hour < 20:
        return "المغرب"
    return "بالليل"


def spoken_time(t: time) -> str:
    """Saudi spoken form without "الساعة": 16:30 -> "أربع ونص العصر"."""
    hour12 = t.hour % 12 or 12
    next12 = hour12 % 12 + 1
    minute_phrases = {
        0: hour_word(hour12),
        5: f"{hour_word(hour12)} وخمس",
        10: f"{hour_word(hour12)} وعشر",
        15: f"{hour_word(hour12)} وربع",
        20: f"{hour_word(hour12)} وثلث",
        30: f"{hour_word(hour12)} ونص",
        40: f"{hour_word(next12)} إلا ثلث",
        45: f"{hour_word(next12)} إلا ربع",
        50: f"{hour_word(next12)} إلا عشر",
        55: f"{hour_word(next12)} إلا خمس",
    }
    phrase = minute_phrases.get(t.minute)
    if phrase is None:
        phrase = f"{hour_word(hour12)} و{number_to_words(t.minute)} دقيقة"
    return f"{phrase} {_period_word(t)}"
