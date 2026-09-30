"""Per-turn stage timestamps and running percentiles."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

STAGES = ("stt_ms", "llm_ttft_ms", "llm_phrase_ms", "tts_ms", "e2e_ms")


@dataclass
class TurnLatency:
    """perf_counter() marks for one turn. Only the first call to `mark` per stage counts."""

    speech_end: float | None = None
    marks: dict[str, float] = field(default_factory=dict)
    used_filler: bool = False

    def mark(self, stage: str, at: float | None = None) -> None:
        self.marks.setdefault(stage, at if at is not None else time.perf_counter())

    def _span(self, start: str | float | None, end: str) -> float | None:
        begin = self.marks.get(start) if isinstance(start, str) else start
        finish = self.marks.get(end)
        if begin is None or finish is None:
            return None
        return round((finish - begin) * 1000, 1)

    def as_dict(self) -> dict[str, float | None]:
        """Milliseconds per stage: endpointing, LLM first token and first phrase, TTS, total."""
        return {
            "stt_ms": self._span(self.speech_end, "stt_final"),
            "llm_ttft_ms": self._span("stt_final", "llm_first_token"),
            "llm_phrase_ms": self._span("stt_final", "first_phrase"),
            "tts_ms": self._span("tts_request", "first_audio"),
            "e2e_ms": self._span(self.speech_end, "first_audio"),
        }


def percentiles(values: list[float], qs: tuple[int, ...] = (50, 95)) -> dict[str, float | None]:
    if not values:
        return {f"p{q}": None for q in qs}
    return {f"p{q}": round(float(np.percentile(values, q)), 1) for q in qs}


@dataclass
class LatencyStats:
    samples: dict[str, list[float]] = field(default_factory=lambda: {s: [] for s in STAGES})

    def add(self, turn: TurnLatency) -> None:
        for stage, value in turn.as_dict().items():
            if value is not None:
                self.samples[stage].append(value)

    def summary(self) -> dict[str, dict[str, float | None]]:
        return {stage: percentiles(values) for stage, values in self.samples.items()}
