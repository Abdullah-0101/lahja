"""Word error rate for Arabic (and mixed) transcripts."""

from __future__ import annotations

import re

from lahja.normalization.numbers import words_to_numbers

_PUNCT = re.compile(r"[^\w\s]")


def normalize_for_wer(text: str) -> list[str]:
    """Orthographic normalization, spoken numbers as digits, punctuation removed."""
    return _PUNCT.sub(" ", words_to_numbers(text)).split()


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edit distance in words, reference length) after normalization."""
    ref, hyp = normalize_for_wer(reference), normalize_for_wer(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i]
        for j, h in enumerate(hyp, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1], len(ref)


def wer(pairs: list[tuple[str, str]]) -> float | None:
    """Corpus WER over (reference, hypothesis) pairs."""
    errors = total = 0
    for reference, hypothesis in pairs:
        e, n = word_errors(reference, hypothesis)
        errors, total = errors + e, total + n
    return errors / total if total else None
