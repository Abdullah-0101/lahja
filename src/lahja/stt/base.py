"""Streaming speech-to-text interface."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from enum import StrEnum


class TranscriptKind(StrEnum):
    SPEECH_STARTED = "speech_started"
    PARTIAL = "partial"
    FINAL = "final"


@dataclass(frozen=True)
class TranscriptEvent:
    kind: TranscriptKind
    text: str = ""
    confidence: float | None = None
    # End of the recognized speech, in seconds from the start of the audio stream.
    audio_end_s: float | None = None


class STTStream(ABC):
    """One continuous recognition session fed with 16-bit mono PCM."""

    @abstractmethod
    async def send_audio(self, pcm: bytes) -> None: ...

    @abstractmethod
    def events(self) -> AsyncIterator[TranscriptEvent]: ...

    @abstractmethod
    async def close(self) -> None: ...


class STTProvider(ABC):
    """Factory for recognition streams."""

    #: False for providers that only emit finals (barge-in then uses SPEECH_STARTED).
    emits_partials: bool = True

    @abstractmethod
    async def open_stream(self, *, sample_rate: int, phrases: Sequence[str] = ()) -> STTStream: ...


class QueuedSTTStream(STTStream):
    """Base for streams whose provider pushes events from callbacks or reader tasks."""

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[TranscriptEvent | None] = asyncio.Queue()

    def emit(self, event: TranscriptEvent) -> None:
        self._queue.put_nowait(event)

    def emit_threadsafe(self, event: TranscriptEvent | None) -> None:
        self._loop.call_soon_threadsafe(self._queue.put_nowait, event)

    def finish(self) -> None:
        self._queue.put_nowait(None)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while (event := await self._queue.get()) is not None:
            yield event
