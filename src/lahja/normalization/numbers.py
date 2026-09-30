"""Spoken numbers (Saudi colloquial, MSA, and English) <-> integers."""

from __future__ import annotations

from lahja.normalization.text import normalize_arabic

# Keys are in `normalize_arabic` form. "صفر" is omitted on purpose: it is also a Hijri month.
_UNITS: dict[str, int] = {
    "واحد": 1, "وحده": 1, "احدي": 1, "one": 1,
    "اثنين": 2, "اثنان": 2, "اثنا": 2, "اثني": 2, "ثنين": 2, "ثنتين": 2, "اتنين": 2, "two": 2,
    "ثلاث": 3, "ثلاثه": 3, "تلات": 3, "three": 3,
    "اربع": 4, "اربعه": 4, "four": 4,
    "خمس": 5, "خمسه": 5, "five": 5,
    "ست": 6, "سته": 6, "six": 6,
    "سبع": 7, "سبعه": 7, "seven": 7,
    "ثمان": 8, "ثماني": 8, "ثمانيه": 8, "ثمنيه": 8, "eight": 8,
    "تسع": 9, "تسعه": 9, "nine": 9,
    "عشر": 10, "عشره": 10, "ten": 10,
    "احدعش": 11, "احدعشر": 11, "حداعش": 11, "eleven": 11,
    "اثنعش": 12, "اطنعش": 12, "اثنعشر": 12, "twelve": 12,
    "ثلطعش": 13, "ثلاثطعش": 13, "thirteen": 13,
    "اربعطعش": 14, "اربعتعش": 14, "fourteen": 14,
    "خمسطعش": 15, "خمستعش": 15, "fifteen": 15,
    "ستعش": 16, "سطعش": 16, "sixteen": 16,
    "سبعطعش": 17, "سبعتعش": 17, "seventeen": 17,
    "ثمنطعش": 18, "ثمانطعش": 18, "eighteen": 18,
    "تسعطعش": 19, "تسعتعش": 19, "nineteen": 19,
}  # fmt: skip
_TENS: dict[str, int] = {
    "عشرين": 20, "عشرون": 20, "twenty": 20,
    "ثلاثين": 30, "ثلاثون": 30, "thirty": 30,
    "اربعين": 40, "اربعون": 40, "forty": 40,
    "خمسين": 50, "خمسون": 50, "fifty": 50,
    "ستين": 60, "ستون": 60, "sixty": 60,
    "سبعين": 70, "سبعون": 70, "seventy": 70,
    "ثمانين": 80, "ثمانون": 80, "eighty": 80,
    "تسعين": 90, "تسعون": 90, "ninety": 90,
}  # fmt: skip
_BIG: dict[str, int] = {
    "ميه": 100, "مايه": 100, "مئه": 100, "hundred": 100, "ميتين": 200, "مئتين": 200,
    "ثلاثميه": 300, "اربعميه": 400, "خمسميه": 500, "ستميه": 600, "سبعميه": 700,
    "ثمانميه": 800, "تسعميه": 900,
    "الف": 1000, "thousand": 1000, "الفين": 2000,
}  # fmt: skip
WORD_VALUES: dict[str, int] = {**_UNITS, **_TENS, **_BIG}
_TENS_VALUES = frozenset(range(20, 100, 10))


def _can_follow(prev: int, value: int, *, joined: bool) -> bool:
    """Whether `value` continues a number that ended with `prev`.

    "خمسة وعشرين" (unit + و + tens) and "مية وخمسين" continue; "أربع وعشر" does not,
    because in speech that means ten past four, not fourteen.
    """
    if joined:
        return (1 <= prev <= 9 and value in _TENS_VALUES) or (prev >= 100 and value < prev)
    return (
        (1 <= prev <= 9 and value in (10, 100, 1000))  # "خمسة عشر", "ثلاث مية"
        or (prev in _TENS_VALUES and 1 <= value <= 9)  # "twenty five"
    )


def words_to_numbers(text: str) -> str:
    """Normalize `text` and replace spoken-number word runs with ASCII digits.

    >>> words_to_numbers("بكرة الساعة اربع ونص")
    'بكره الساعه 4 ونص'
    >>> words_to_numbers("خمسة وعشرين اكتوبر")
    '25 اكتوبر'
    """
    tokens = normalize_arabic(text).split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        value, consumed = _parse_run(tokens, i)
        if consumed:
            out.append(str(value))
            i += consumed
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def _parse_run(tokens: list[str], start: int) -> tuple[int, int]:
    """Parse the longest number-word run starting at `start`; returns (value, tokens used)."""
    total = 0
    current = 0
    last: int | None = None
    i = start
    while i < len(tokens):
        token = tokens[i]
        joined = last is not None and token.startswith("و") and token not in WORD_VALUES
        value = WORD_VALUES.get(token[1:] if joined else token)
        if value is None or (last is not None and not _can_follow(last, value, joined=joined)):
            break
        if value in (100, 1000) and not joined and 0 < current < 10:
            current *= value  # "ثلاث مية"
        elif value >= 1000:
            total += value
        else:
            current += value
        last = value
        i += 1
    return total + current, i - start


_HOURS_SPOKEN = {
    1: "وحدة", 2: "ثنتين", 3: "ثلاث", 4: "أربع", 5: "خمس", 6: "ست",
    7: "سبع", 8: "ثمان", 9: "تسع", 10: "عشر", 11: "إحدعش", 12: "اثنعش",
}  # fmt: skip
_ONES_M = [
    "", "واحد", "اثنين", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة",
    "إحدى عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر", "خمسة عشر", "ستة عشر", "سبعة عشر",
    "ثمانية عشر", "تسعة عشر",
]  # fmt: skip
_TENS_WORDS = ["", "", "عشرين", "ثلاثين", "أربعين", "خمسين", "ستين", "سبعين", "ثمانين", "تسعين"]
_HUNDREDS = ["", "مية", "ميتين", "ثلاثمية", "أربعمية", "خمسمية", "ستمية", "سبعمية", "ثمانمية",
             "تسعمية"]  # fmt: skip


def hour_word(hour12: int) -> str:
    """Colloquial word for a clock hour 1-12 ("الساعة أربع")."""
    return _HOURS_SPOKEN[hour12]


def number_to_words(n: int) -> str:
    """Arabic words for 0 <= n < 10000, e.g. 25 -> "خمسة وعشرين"."""
    if n == 0:
        return "صفر"
    if not 0 < n < 10_000:
        raise ValueError(f"unsupported number: {n}")
    parts: list[str] = []
    thousands, rest = divmod(n, 1000)
    if thousands:
        parts.append({1: "ألف", 2: "ألفين"}.get(thousands, f"{_ONES_M[thousands]} آلاف"))
    hundreds, rest = divmod(rest, 100)
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if rest:
        if rest < 20:
            parts.append(_ONES_M[rest])
        else:
            tens, ones = divmod(rest, 10)
            parts.append(f"{_ONES_M[ones]} و{_TENS_WORDS[tens]}" if ones else _TENS_WORDS[tens])
    return " و".join(parts)


def digits_spoken(digits: str) -> str:
    """Read a code digit by digit: "4521" -> "أربعة، خمسة، اثنين، واحد"."""
    return "، ".join(number_to_words(int(d)) for d in digits if d.isdigit())
