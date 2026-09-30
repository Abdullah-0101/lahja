"""Deepgram live transcription over its WebSocket API."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlencode

import websockets

from lahja.stt.base import QueuedSTTStream, STTProvider, STTStream, TranscriptEvent, TranscriptKind

_URL = "wss://api.deepgram.com/v1/listen"


class DeepgramSTT(STTProvider):
    """Check that your Deepgram model supports the configured language (default "ar")."""

    def __init__(self, *, key: str, model: str, language: str) -> None:
        self._key = key
        self._model = model
        self._language = language

    async def open_stream(self, *, sample_rate: int, phrases: Sequence[str] = ()) -> STTStream:
        query = urlencode(
            {
                "model": self._model,
                "language": self._language,
                "encoding": "linear16",
                "sample_rate": sample_rate,
                "channels": 1,
                "interim_results": "true",
                "punctuate": "true",
                "endpointing": 300,
                "utterance_end_ms": 1000,
                "vad_events": "true",
            }
        )
        ws = await websockets.connect(
            f"{_URL}?{query}", additional_headers={"Authorization": f"Token {self._key}"}
        )
        return _DeepgramStream(ws)


class _DeepgramStream(QueuedSTTStream):
    def __init__(self, ws: websockets.ClientConnection) -> None:
        super().__init__()
        self._ws = ws
        self._segments: list[str] = []
        self._confidences: list[float] = []
        self._last_send = time.monotonic()
        self._reader = asyncio.create_task(self._read())
        self._keepalive = asyncio.create_task(self._keep_alive())

    async def send_audio(self, pcm: bytes) -> None:
        self._last_send = time.monotonic()
        await self._ws.send(pcm)

    async def close(self) -> None:
        self._keepalive.cancel()
        with contextlib.suppress(websockets.ConnectionClosed):
            await self._ws.send(json.dumps({"type": "CloseStream"}))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._reader, timeout=3)
        await self._ws.close()

    async def _keep_alive(self) -> None:
        while True:
            await asyncio.sleep(4)
            if time.monotonic() - self._last_send > 4:
                await self._ws.send(json.dumps({"type": "KeepAlive"}))

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                self._handle(json.loads(raw))
        except websockets.ConnectionClosed:
            pass
        finally:
            self.finish()

    def _handle(self, data: dict[str, Any]) -> None:
        kind = data.get("type")
        if kind == "SpeechStarted":
            self.emit(TranscriptEvent(TranscriptKind.SPEECH_STARTED))
        elif kind == "UtteranceEnd" and self._segments:
            self._final(float(data.get("last_word_end", 0.0)))
        elif kind == "Results":
            alt = data["channel"]["alternatives"][0]
            text = alt.get("transcript", "").strip()
            if data.get("is_final"):
                if text:
                    self._segments.append(text)
                    self._confidences.append(float(alt.get("confidence", 0.0)))
                if data.get("speech_final") and self._segments:
                    self._final(float(data["start"]) + float(data["duration"]))
                elif self._segments:
                    self.emit(TranscriptEvent(TranscriptKind.PARTIAL, " ".join(self._segments)))
            elif text:
                self.emit(
                    TranscriptEvent(TranscriptKind.PARTIAL, " ".join([*self._segments, text]))
                )

    def _final(self, end: float) -> None:
        confidence = sum(self._confidences) / len(self._confidences) if self._confidences else None
        self.emit(TranscriptEvent(TranscriptKind.FINAL, " ".join(self._segments), confidence, end))
        self._segments, self._confidences = [], []
