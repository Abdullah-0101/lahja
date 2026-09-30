"""Make LLM text safe and natural for TTS."""

from __future__ import annotations

import re
from datetime import date

from lahja.normalization.dates import spoken_date
from lahja.normalization.times import spoken_time, to_24h

_MARKDOWN = re.compile(r"[*_#`>|~]+|^\s*[-•]\s+", re.MULTILINE)
_EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿️]")
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_CLOCK = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])")
_SPACES = re.compile(r"[ \t]+")


def _say_date(m: re.Match[str]) -> str:
    try:
        return spoken_date(date(int(m[1]), int(m[2]), int(m[3])))
    except ValueError:
        return m.group(0)


def _say_time(m: re.Match[str]) -> str:
    resolved = to_24h(int(m[1]), int(m[2]), None)
    return spoken_time(resolved) if resolved else m.group(0)


def prepare_for_speech(text: str) -> str:
    """Strip markdown and emoji; turn ISO dates and HH:MM clock times into spoken Arabic."""
    text = _EMOJI.sub("", _MARKDOWN.sub("", text))
    text = _ISO_DATE.sub(_say_date, text)
    text = _CLOCK.sub(_say_time, text)
    return _SPACES.sub(" ", text).strip()
