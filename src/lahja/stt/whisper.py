"""Offline fallback: energy VAD + faster-whisper per utterance (install `--extra whisper`)."""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

from lahja.stt.base import QueuedSTTStream, STTProvider, STTStream, TranscriptEvent, TranscriptKind
from lahja.stt.vad import EnergyVAD

_PREROLL_SECONDS = 0.3


class WhisperSTT(STTProvider):
    emits_partials = False

    def __init__(self, *, model: str, device: str, compute_type: str, language: str = "ar") -> None:
        self._args = (model, device, compute_type)
        self._language = language
        self._model: Any = None
        self._lock = threading.Lock()

    def model(self) -> Any:
        """Load the model once, lazily (the first load downloads weights)."""
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                size, device, compute_type = self._args
                self._model = WhisperModel(size, device=device, compute_type=compute_type)
            return self._model

    async def open_stream(self, *, sample_rate: int, phrases: Sequence[str] = ()) -> STTStream:
        await asyncio.to_thread(self.model)
        return _WhisperStream(self, sample_rate, " ".join(phrases))

    def transcribe(self, audio: np.ndarray, prompt: str) -> tuple[str, float | None]:
        segments, _ = self.model().transcribe(
            audio,
            language=self._language,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
        )
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        if not segments:
            return text, None
        avg_logprob = sum(s.avg_logprob for s in segments) / len(segments)
        return text, math.exp(avg_logprob)


class _WhisperStream(QueuedSTTStream):
    def __init__(self, provider: WhisperSTT, sample_rate: int, prompt: str) -> None:
        super().__init__()
        self._provider = provider
        self._rate = sample_rate
        self._prompt = prompt
        self._vad = EnergyVAD(sample_rate)
        self._audio = bytearray()  # the whole stream; trimmed per utterance
        self._audio_start = 0  # stream sample index of self._audio[0]
        self._utterance_start: int | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    async def send_audio(self, pcm: bytes) -> None:
        self._audio += pcm
        for event in self._vad.process(pcm):
            if event.kind == "start":
                self._utterance_start = max(
                    self._audio_start, event.sample - int(_PREROLL_SECONDS * self._rate)
                )
                self.emit(TranscriptEvent(TranscriptKind.SPEECH_STARTED))
            elif self._utterance_start is not None:
                self._finish_utterance(self._utterance_start, event.sample)
        if self._utterance_start is None and len(self._audio) > self._rate:  # keep ~0.5 s
            drop = len(self._audio) - self._rate
            drop -= drop % 2
            del self._audio[:drop]
            self._audio_start += drop // 2

    def _finish_utterance(self, start: int, end: int) -> None:
        lo = (start - self._audio_start) * 2
        hi = (end - self._audio_start) * 2
        pcm = bytes(self._audio[lo:hi])
        del self._audio[:hi]
        self._audio_start = end
        self._utterance_start = None
        task = asyncio.create_task(self._transcribe(pcm, end / self._rate))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _transcribe(self, pcm: bytes, end_seconds: float) -> None:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        text, confidence = await asyncio.to_thread(self._provider.transcribe, audio, self._prompt)
        if text:
            self.emit(TranscriptEvent(TranscriptKind.FINAL, text, confidence, end_seconds))

    async def close(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self.finish()
