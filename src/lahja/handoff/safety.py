"""Deterministic detection of dental emergencies that must skip the LLM entirely.

Patterns use `normalize_arabic` spellings (ة -> ه, ئ -> ي, أ -> ا).
"""

from __future__ import annotations

import re

from lahja.normalization.text import normalize_arabic

_SEVERE = r"(?:ما وقف|ما يوقف|مايوقف|ما وقفت|ما يبي يوقف|قوي|شديد|كثير|مستمر|من ساعه|من ساعات)"
_BREATH = r"(?:تنفسي|اتنفس|تنفس|التنفس|ابلع|البلع)"
_SWOLLEN = r"(?:تورم|ورم|منفخ|انتفاخ|متورم|منتفخ)"
_WORDS = r"(?:\s+\S+)"

_PATTERNS: dict[str, re.Pattern[str]] = {
    "severe_bleeding": re.compile(
        rf"(?<!\S)(?:نزيف|ينزف|نزف|الدم|دم){_WORDS}{{0,4}}\s+{_SEVERE}"
        r"|bleeding (?:heavily|a lot|won.?t stop|nonstop|non-stop)|can.?t stop (?:the )?bleeding"
    ),
    "airway": re.compile(
        rf"(?:ما اقدر|مااقدر|ما قادر|مو قادر|صعب|صعوبه|ضيق){_WORDS}{{0,2}}\s+{_BREATH}"
        rf"|{_SWOLLEN}{_WORDS}{{0,6}}\s+(?:{_BREATH}|عيني|عيوني|رقبتي)"
        r"|can.?t (?:breathe|swallow)|trouble (?:breathing|swallowing)|swelling .{0,30}(?:eye|neck)"
    ),
    "trauma": re.compile(
        rf"(?:حادث|طحت|انضربت|ضربه قويه){_WORDS}{{0,6}}\s+(?:فكي|الفك|وجهي|الوجه)"
        r"|(?:انكسر|مكسور|كسر) (?:فكي|الفك)|broken jaw|jaw (?:is )?broken|car accident"
    ),
    "explicit": re.compile(r"حاله طاريه|حاله طواري|\bطواري\b|\bemergency\b"),
}


def detect_emergency(text: str) -> str | None:
    """The emergency category mentioned in `text`, or None."""
    norm = normalize_arabic(text)
    return next((name for name, pattern in _PATTERNS.items() if pattern.search(norm)), None)
