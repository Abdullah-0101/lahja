"""Split streaming LLM text into phrases that can be synthesized independently."""

from __future__ import annotations

import re

# Sentence or clause punctuation followed by whitespace (so "16:30" and "2.5" don't split).
_BOUNDARY = re.compile(r"[.!?؟؛،,:]+(?=\s)|\n")


class PhraseChunker:
    """Releases the first phrase early (low latency) and later phrases in fuller clauses."""

    def __init__(
        self, first_min_chars: int = 10, min_chars: int = 40, max_chars: int = 160
    ) -> None:
        self._buffer = ""
        self._first_min = first_min_chars
        self._min = min_chars
        self._max = max_chars
        self.emitted = 0

    def push(self, delta: str) -> list[str]:
        self._buffer += delta
        phrases = []
        while (phrase := self._take()) is not None:
            phrases.append(phrase)
        return phrases

    def flush(self) -> str | None:
        phrase, self._buffer = self._buffer.strip(), ""
        if not phrase:
            return None
        self.emitted += 1
        return phrase

    def _take(self) -> str | None:
        minimum = self._first_min if self.emitted == 0 else self._min
        cut = next((m.end() for m in _BOUNDARY.finditer(self._buffer) if m.end() >= minimum), None)
        if cut is None and len(self._buffer) > self._max:
            cut = self._buffer.rfind(" ", 0, self._max)
            cut = cut if cut > 0 else self._max
        if cut is None:
            return None
        phrase, self._buffer = self._buffer[:cut].strip(), self._buffer[cut:]
        if not phrase:
            return None
        self.emitted += 1
        return phrase
