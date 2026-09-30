"""Arabic normalization: digits, orthography, spoken numbers, dates, times, speech forms."""

from lahja.normalization.annotate import Annotation, annotate
from lahja.normalization.dates import find_dates, format_date, parse_date, spoken_date
from lahja.normalization.digits import to_ascii_digits
from lahja.normalization.numbers import digits_spoken, number_to_words, words_to_numbers
from lahja.normalization.speech import prepare_for_speech
from lahja.normalization.text import normalize_arabic, normalize_name
from lahja.normalization.times import find_times, parse_time, spoken_time

__all__ = [
    "Annotation",
    "annotate",
    "digits_spoken",
    "find_dates",
    "find_times",
    "format_date",
    "normalize_arabic",
    "normalize_name",
    "number_to_words",
    "parse_date",
    "parse_time",
    "prepare_for_speech",
    "spoken_date",
    "spoken_time",
    "to_ascii_digits",
    "words_to_numbers",
]
