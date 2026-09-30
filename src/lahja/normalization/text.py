"""Orthographic normalization used for matching (never for display)."""

import re

from lahja.normalization.digits import to_ascii_digits

_DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_ALEF = re.compile("[إأآٱ]")
_PUNCT = re.compile(r"[^\w\s:/\-]")
_SPACES = re.compile(r"\s+")
_NAME_TITLES = re.compile(r"^(?:د|دكتور|دكتوره|الدكتور|الدكتوره|dr|doctor)\.?\s+")


def normalize_arabic(text: str) -> str:
    """Fold spelling variants so equivalent Arabic strings compare equal.

    Unifies alef forms, taa marbuta/haa, alef maqsura/yaa, hamza carriers, removes
    diacritics and tatweel, converts digits to ASCII, lowercases Latin, and strips
    punctuation except `:`, `/` and `-` (kept for times and dates).
    """
    text = to_ascii_digits(text)
    text = _DIACRITICS.sub("", text).replace("\u0640", "")
    text = _ALEF.sub("ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    text = _PUNCT.sub(" ", text.lower())
    return _SPACES.sub(" ", text).strip()


def normalize_name(name: str) -> str:
    """Canonical key for a person's name: normalized, titles removed, `عبد ال` joined."""
    text = normalize_arabic(name)
    text = _NAME_TITLES.sub("", text)
    text = re.sub(r"\bعبد\s+ال", "عبدال", text)
    text = re.sub(r"\bابو\s+", "ابو", text)
    return text


def is_negated(text: str, start: int, negators: frozenset[str]) -> bool:
    """Whether the expression at `start` is preceded by a negator ("مو الأربعاء", "not Wed")."""
    before = text[:start].split()
    if before and before[-1] in negators:
        return True
    return len(before) >= 2 and before[-1] in {"of", "عن"} and before[-2] in negators
