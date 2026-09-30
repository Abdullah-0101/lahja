"""PCM helpers and the clock that maps audio positions to arrival times."""

from __future__ import annotations

import bisect
import time
from collections import deque


def pcm_seconds(n_bytes: int, sample_rate: int) -> float:
    """Duration of 16-bit mono PCM."""
    return n_bytes / (2 * sample_rate)


class AudioClock:
    """Remembers when each piece of caller audio reached the server.

    STT results report where speech ended *within the audio stream*; this converts that
    offset into the wall-clock moment the audio arrived, which is when the caller stopped
    talking as far as the server can know.
    """

    def __init__(self, sample_rate: int, history_seconds: float = 120.0) -> None:
        self._rate = sample_rate
        self._samples = 0
        max_marks = int(history_seconds * 50)  # ~20 ms frames
        self._ends: deque[float] = deque(maxlen=max_marks)
        self._times: deque[float] = deque(maxlen=max_marks)

    def advance(self, n_bytes: int) -> None:
        self._samples += n_bytes // 2
        self._ends.append(self._samples / self._rate)
        self._times.append(time.perf_counter())

    @property
    def position(self) -> float:
        """Seconds of audio received so far."""
        return self._samples / self._rate

    def arrival_time(self, audio_seconds: float) -> float | None:
        """perf_counter() when the audio at `audio_seconds` arrived (None if unknown)."""
        index = bisect.bisect_left(self._ends, audio_seconds)
        if not self._ends or index >= len(self._ends):
            return self._times[-1] if self._ends else None
        return self._times[index]
