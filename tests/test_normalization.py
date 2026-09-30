from __future__ import annotations

from datetime import date, time

import pytest

from lahja.normalization import (
    annotate,
    digits_spoken,
    find_dates,
    normalize_arabic,
    normalize_name,
    number_to_words,
    parse_date,
    parse_time,
    prepare_for_speech,
    spoken_date,
    spoken_time,
    to_ascii_digits,
    words_to_numbers,
)
from lahja.normalization.hijri import HIJRI_MONTH_ALIASES, from_hijri, to_hijri
from lahja.normalization.times import find_times

TODAY = date(2026, 10, 4)  # Sunday


def test_arabic_indic_and_persian_digits() -> None:
    assert to_ascii_digits("الساعة ٤:٣٠ يوم ١٥") == "الساعة 4:30 يوم 15"
    assert to_ascii_digits("۱۲۳") == "123"


def test_orthographic_normalization() -> None:
    assert normalize_arabic("أحمد إبراهيم") == normalize_arabic("احمد ابراهيم")
    assert normalize_arabic("مَوْعِدٌ") == "موعد"
    assert normalize_arabic("الساعـــة") == "الساعه"
    assert normalize_arabic("مستشفى") == "مستشفي"
    assert normalize_name("د. عبد الله القحطاني") == "عبدالله القحطاني"
    assert normalize_name("نورة") == normalize_name("نوره")


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("خمسة وعشرين", "25"),
        ("ثلاثة عشر", "13"),
        ("خمسطعش", "15"),
        ("اطنعش", "12"),
        ("ثنتين", "2"),
        ("مية وخمسين", "150"),
        ("ثلاث مية", "300"),
        ("ألفين وستة وعشرين", "2026"),
        ("twenty five", "25"),
        # "أربع وعشر" is ten past four, not fourteen
        ("اربع وعشر", "4 وعشر"),
        ("اربع ونص", "4 ونص"),
    ],
)
def test_words_to_numbers(spoken: str, expected: str) -> None:
    assert words_to_numbers(spoken) == expected


def test_number_to_words_round_trip() -> None:
    for n in (1, 2, 7, 11, 15, 20, 25, 99, 150, 300, 2026):
        assert words_to_numbers(number_to_words(n)) == str(n), n
    assert digits_spoken("4521") == "أربعة، خمسة، اثنين، واحد"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("اليوم", date(2026, 10, 4)),
        ("بكرة", date(2026, 10, 5)),
        ("باكر الصبح", date(2026, 10, 5)),
        ("بعد بكرة", date(2026, 10, 6)),
        ("عقب بكرة", date(2026, 10, 6)),  # Najdi
        ("باچر", date(2026, 10, 5)),  # Gulf
        ("بعد يومين", date(2026, 10, 6)),
        ("بعد ٣ أيام", date(2026, 10, 7)),
        ("بعد أسبوع", date(2026, 10, 11)),
        ("الخميس", date(2026, 10, 8)),
        ("يوم الثلوث", date(2026, 10, 6)),  # Saudi colloquial Tuesday
        ("الربوع", date(2026, 10, 7)),  # Saudi colloquial Wednesday
        ("الأحد", date(2026, 10, 11)),  # bare weekday = next occurrence after today
        ("الأحد هذا", date(2026, 10, 4)),
        ("الخميس الجاي", date(2026, 10, 8)),
        ("الخميس الأسبوع الجاي", date(2026, 10, 15)),
        ("الأسبوع الجاي يوم الاثنين", date(2026, 10, 12)),
        ("آخر الأسبوع", date(2026, 10, 8)),
        ("١٥ أكتوبر", date(2026, 10, 15)),
        ("خمسطعش أكتوبر", date(2026, 10, 15)),
        ("خمسة وعشرين من شهر عشرة", date(2026, 10, 25)),
        ("١٥/١٠", date(2026, 10, 15)),
        ("٢ أكتوبر", date(2027, 10, 2)),  # already passed this year
        ("يوم ٢٠", date(2026, 10, 20)),
        ("2026-10-09", date(2026, 10, 9)),
        ("tomorrow", date(2026, 10, 5)),
        ("next Thursday", date(2026, 10, 8)),
        ("October 20", date(2026, 10, 20)),
        ("the 12th of October", date(2026, 10, 12)),
    ],
)
def test_parse_date(text: str, expected: date) -> None:
    assert parse_date(text, TODAY) == expected


def test_hijri_dates() -> None:
    assert to_hijri(TODAY) == (1448, 4, 23)
    assert from_hijri(1448, 4, 23) == TODAY
    # 3 Jumada al-Ula 1448 is upcoming; 10 Rabi al-Akhir already passed -> next Hijri year.
    assert parse_date("٣ جمادى الأولى", TODAY) == from_hijri(1448, 5, 3)
    assert parse_date("١٠ ربيع الآخر", TODAY) == from_hijri(1449, 4, 10)
    assert parse_date("5 رجب 1448", TODAY) == from_hijri(1448, 7, 5)
    assert all(normalize_arabic(alias) == alias for alias in HIJRI_MONTH_ALIASES)


def test_next_week_is_a_range() -> None:
    (match,) = find_dates("أبي موعد الأسبوع الجاي", TODAY)
    assert (match.start, match.end) == (date(2026, 10, 11), date(2026, 10, 15))
    assert parse_date("الأسبوع الجاي", TODAY) is None


def test_correction_marks_rejected_date() -> None:
    matches = find_dates("لا، الخميس مو الأربعاء", TODAY)
    assert [(m.start, m.negated) for m in matches] == [
        (date(2026, 10, 8), False),
        (date(2026, 10, 7), True),
    ]
    assert parse_date("لا، الخميس مو الأربعاء", TODAY) == date(2026, 10, 8)
    assert parse_date("بدل الأربعاء خله الخميس", TODAY) == date(2026, 10, 8)
    assert parse_date("Thursday not Wednesday", TODAY) == date(2026, 10, 8)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("الساعة أربع", time(16, 0)),
        ("الساعة عشر", time(10, 0)),
        ("الساعة ١٢", time(12, 0)),
        ("أربع ونص العصر", time(16, 30)),
        ("الساعة ٤ ونص", time(16, 30)),
        ("خمس إلا ربع", time(16, 45)),
        ("الساعة ست وثلث بالليل", time(18, 20)),
        ("عشر الصبح", time(10, 0)),
        ("الساعة وحدة الظهر", time(13, 0)),
        ("الساعة ١١ الصبح", time(11, 0)),
        ("سبع المسا", time(19, 0)),
        ("الساعة ٤:٣٠", time(16, 30)),
        ("16:30", time(16, 30)),
        ("4:30 pm", time(16, 30)),
        ("4pm", time(16, 0)),
        ("at 10", time(10, 0)),
        ("at 4 30", time(16, 30)),
        ("half past five", time(17, 30)),
        ("quarter to six", time(17, 45)),
        ("الساعة ٤ و ١٠ دقايق", time(16, 10)),
    ],
)
def test_parse_time(text: str, expected: time) -> None:
    assert parse_time(text) == expected


def test_time_windows_and_non_times() -> None:
    (window,) = find_times("أبي بكرة العصر")
    assert (window.start, window.end) == (time(15), time(18))
    (after,) = find_times("أي وقت بعد الساعة ست")
    assert (after.start, after.end) == (time(18), time(21))
    assert find_times("صباح الخير") == []
    assert find_times("عندي ٣ عيال") == []
    assert find_times("بعد ٣ أيام") == []


def test_rejected_time() -> None:
    assert parse_time("لا، الساعة خمس مو الساعة أربع") == time(17, 0)
    assert parse_time("5pm instead of 4pm") == time(17, 0)


def test_spoken_forms() -> None:
    assert spoken_time(time(16, 30)) == "أربع ونص العصر"
    assert spoken_time(time(9, 0)) == "تسع الصبح"
    assert spoken_time(time(12, 45)) == "وحدة إلا ربع الظهر"
    assert spoken_time(time(20, 0)) == "ثمان بالليل"
    assert spoken_date(date(2026, 10, 5), TODAY) == "بكرة، الاثنين خمسة أكتوبر"
    assert spoken_date(date(2026, 10, 15), TODAY) == "يوم الخميس خمسة عشر أكتوبر"


def test_prepare_for_speech() -> None:
    text = "**تمام!** موعدك 2026-10-05 الساعة 16:30 👍"
    assert prepare_for_speech(text) == "تمام! موعدك يوم الاثنين خمسة أكتوبر الساعة أربع ونص العصر"


def test_annotation_lines() -> None:
    lines = annotate("لا، الخميس مو الأربعاء، الساعة أربع ونص", TODAY).lines()
    assert lines == [
        'date "الخميس" → 2026-10-08 (الخميس)',
        'date "الاربعاء" → 2026-10-07 (الأربعاء) [caller is rejecting this date]',
        'time "الساعه 4 ونص" → 16:30',
    ]
    closed = annotate("الجمعة", TODAY, frozenset({4})).lines()
    assert closed == ['date "الجمعه" → 2026-10-09 (الجمعة) — clinic closed that day']
