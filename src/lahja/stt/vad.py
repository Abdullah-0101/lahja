"""A small energy-based voice activity detector for 16-bit PCM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VADEvent:
    kind: str  # "start" | "end"
    sample: int  # stream position (samples) where speech started or ended


class EnergyVAD:
    """Adaptive-threshold VAD over 20 ms frames.

    Speech starts after `start_frames` loud frames and ends after `end_frames` quiet ones.
    The noise floor adapts only while nobody is talking.
    """

    def __init__(
        self,
        sample_rate: int,
        *,
        frame_ms: int = 20,
        start_frames: int = 3,
        end_frames: int = 30,
        min_rms: float = 250.0,
        ratio: float = 3.0,
    ) -> None:
        self.frame = sample_rate * frame_ms // 1000
        self._start_frames = start_frames
        self._end_frames = end_frames
        self._min_rms = min_rms
        self._ratio = ratio
        self._noise = min_rms / ratio
        self._pending = np.zeros(0, dtype=np.int16)
        self._position = 0
        self._loud = 0
        self._quiet = 0
        self.speaking = False

    def process(self, pcm: bytes) -> list[VADEvent]:
        samples = np.concatenate([self._pending, np.frombuffer(pcm, dtype=np.int16)])
        events: list[VADEvent] = []
        offset = 0
        while offset + self.frame <= len(samples):
            frame = samples[offset : offset + self.frame].astype(np.float32)
            offset += self.frame
            self._position += self.frame
            rms = float(np.sqrt(np.mean(frame * frame)))
            loud = rms > max(self._min_rms, self._noise * self._ratio)
            if not self.speaking:
                self._noise = 0.95 * self._noise + 0.05 * rms if not loud else self._noise
                self._loud = self._loud + 1 if loud else 0
                if self._loud >= self._start_frames:
                    self.speaking, self._quiet = True, 0
                    events.append(VADEvent("start", self._position - self._loud * self.frame))
            else:
                self._quiet = 0 if loud else self._quiet + 1
                if self._quiet >= self._end_frames:
                    self.speaking, self._loud = False, 0
                    events.append(VADEvent("end", self._position - self._quiet * self.frame))
        self._pending = samples[offset:]
        return events
