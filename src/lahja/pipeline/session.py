"""VoiceSession: orchestrates mic → STT → agent → TTS → speaker for one caller."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import time
from contextlib import aclosing
from typing import Any, Protocol

from lahja.llm.agent import Agent, ToolActivity, TurnDone, TurnInput
from lahja.llm.base import TextDelta, ToolCallStarted
from lahja.llm.prompts import GREETING
from lahja.normalization.speech import prepare_for_speech
from lahja.pipeline.audio import AudioClock, pcm_seconds
from lahja.pipeline.chunker import PhraseChunker
from lahja.pipeline.latency import LatencyStats, TurnLatency
from lahja.stt.base import STTProvider, STTStream, TranscriptEvent, TranscriptKind
from lahja.stt.phrases import recognition_phrases
from lahja.tts.base import TTSError, TTSProvider

log = logging.getLogger(__name__)

FILLER = "لحظة أشيك لك."


class Transport(Protocol):
    """Where the session sends events (JSON) and agent audio (PCM16)."""

    async def send_json(self, data: dict[str, Any]) -> None: ...

    async def send_bytes(self, data: bytes) -> None: ...


class VoiceSession:
    """One conversation. STT and TTS are optional so the page also works text-only."""

    def __init__(
        self,
        agent: Agent,
        transport: Transport,
        *,
        stt: STTProvider | None,
        tts: TTSProvider | None,
        sample_rate: int = 16_000,
        barge_in_min_chars: int = 2,
    ) -> None:
        self.agent = agent
        self.transport = transport
        self.stt = stt
        self.tts = tts
        self.sample_rate = sample_rate
        self.clock = AudioClock(sample_rate)
        self.stats = LatencyStats()
        self._stream: STTStream | None = None
        self._listener: asyncio.Task[None] | None = None
        self._turn: asyncio.Task[None] | None = None
        self._speaking_until = 0.0
        self._filler_pcm: asyncio.Task[bytes] | None = None
        self._warmup: asyncio.Task[None] | None = None
        self.barge_in_min_chars = barge_in_min_chars
        self.barge_ins = 0
        # (phrase, playback start, playback end) for the current reply, to know what was heard.
        self._playback: list[tuple[str, float, float]] = []
        self._interrupted_after: str | None = None

    # --- lifecycle -------------------------------------------------------------

    async def start(self) -> None:
        await self.transport.send_json(
            {
                "type": "ready",
                "llm_ready": self.agent.llm.ready,
                "voice_in": self.stt is not None,
                "voice_out": self.tts is not None,
                "tts_sample_rate": self.tts.sample_rate if self.tts else None,
            }
        )
        if self.stt is not None:
            self._stream = await self.stt.open_stream(
                sample_rate=self.sample_rate, phrases=recognition_phrases()
            )
            self._listener = asyncio.create_task(self._listen(self._stream))
        self._warmup = asyncio.create_task(self.agent.warm())  # runs during the greeting
        if self.tts is not None:
            self._filler_pcm = asyncio.create_task(self._synthesize_all(FILLER))
        self._turn = asyncio.create_task(self._say_greeting())

    async def close(self) -> None:
        tasks = [t for t in (self._turn, self._listener, self._filler_pcm, self._warmup) if t]
        for task in tasks:
            task.cancel()
        if self._stream is not None:
            with contextlib.suppress(Exception):
                await self._stream.close()
        await asyncio.gather(*tasks, return_exceptions=True)

    # --- input -----------------------------------------------------------------

    async def feed_audio(self, pcm: bytes) -> None:
        if self._stream is None:
            return
        self.clock.advance(len(pcm))
        await self._stream.send_audio(pcm)

    async def feed_text(self, text: str) -> None:
        """Typed input: behaves like a final transcript with no speech timing."""
        if text.strip():
            latency = TurnLatency()
            latency.mark("stt_final")
            await self.transport.send_json({"type": "transcript", "kind": "final", "text": text})
            await self._start_turn(TurnInput(text), latency)

    async def _listen(self, stream: STTStream) -> None:
        async for event in stream.events():
            await self._on_transcript(event)
        await self.transport.send_json({"type": "error", "message": "speech recognition stopped"})

    async def _on_transcript(self, event: TranscriptEvent) -> None:
        if event.kind == TranscriptKind.PARTIAL:
            await self.transport.send_json(
                {"type": "transcript", "kind": "partial", "text": event.text}
            )
            if self.speaking and len(event.text.strip()) >= self.barge_in_min_chars:
                await self._barge_in()
        elif event.kind == TranscriptKind.SPEECH_STARTED:
            # Providers without partials can only signal barge-in by speech onset.
            if self.speaking and self.stt is not None and not self.stt.emits_partials:
                await self._barge_in()
        elif event.kind == TranscriptKind.FINAL and event.text.strip():
            latency = TurnLatency()
            latency.mark("stt_final")
            if event.audio_end_s is not None:
                latency.speech_end = self.clock.arrival_time(event.audio_end_s)
            await self.transport.send_json(
                {
                    "type": "transcript",
                    "kind": "final",
                    "text": event.text,
                    "confidence": event.confidence,
                }
            )
            await self._start_turn(TurnInput(event.text, confidence=event.confidence), latency)

    # --- turns -----------------------------------------------------------------

    @property
    def speaking(self) -> bool:
        """Whether agent audio is still queued or playing on the caller's side."""
        return time.perf_counter() < self._speaking_until

    @property
    def playback_remaining(self) -> float:
        """Seconds until the caller has heard all audio sent so far."""
        return max(0.0, self._speaking_until - time.perf_counter())

    async def wait_idle(self) -> None:
        """Wait until the current reply is fully produced and has finished playing."""
        while True:
            if self._turn is not None and not self._turn.done():
                await asyncio.gather(self._turn, return_exceptions=True)
            elif self.speaking:
                await asyncio.sleep(self.playback_remaining)
            else:
                return

    async def _barge_in(self) -> None:
        """The caller talked over the agent: stop audio now and cancel the reply."""
        self.barge_ins += 1
        self._interrupted_after = self._heard_text(time.perf_counter())
        self._speaking_until = 0.0
        await self.transport.send_json({"type": "clear_audio"})
        # Wait for the turn to unwind so its partial reply lands in history before the next.
        if self._turn is not None and not self._turn.done():
            self._turn.cancel()
            await asyncio.gather(self._turn, return_exceptions=True)

    def _heard_text(self, now: float) -> str:
        """Words the caller has heard so far, interpolating inside the phrase playing now."""
        words: list[str] = []
        for text, start, end in self._playback:
            phrase_words = text.split()
            if now >= end:
                words += phrase_words
            elif now > start:
                words += phrase_words[: int(len(phrase_words) * (now - start) / (end - start))]
        return " ".join(words)

    async def _start_turn(self, turn: TurnInput, latency: TurnLatency) -> None:
        if self.speaking or (self._turn is not None and not self._turn.done()):
            await self._barge_in()
        if self._interrupted_after is not None and turn.interrupted_after is None:
            turn = dataclasses.replace(turn, interrupted_after=self._interrupted_after)
        self._interrupted_after = None
        self._turn = asyncio.create_task(self._run_turn(turn, latency))

    async def _run_turn(self, turn: TurnInput, latency: TurnLatency) -> None:
        self._playback = []
        await self.transport.send_json({"type": "state", "value": "thinking"})
        phrases: asyncio.Queue[str | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speak(phrases, latency))
        chunker = PhraseChunker()
        try:
            async with aclosing(self.agent.respond(turn)) as events:
                async for event in events:
                    if isinstance(event, TextDelta):
                        latency.mark("llm_first_token")
                        await self.transport.send_json({"type": "agent_text", "delta": event.text})
                        for phrase in chunker.push(event.text):
                            self._queue_phrase(phrases, phrase, latency)
                    elif isinstance(event, ToolCallStarted):
                        if (rest := chunker.flush()) is not None:
                            self._queue_phrase(phrases, rest, latency)
                        elif phrases.empty() and chunker.emitted == 0 and not latency.used_filler:
                            latency.used_filler = True
                            self._queue_phrase(phrases, FILLER, latency)
                    elif isinstance(event, ToolActivity):
                        await self.transport.send_json(
                            {"type": "tool", "name": event.name, "ok": not event.is_error}
                        )
                    elif isinstance(event, TurnDone):
                        if (rest := chunker.flush()) is not None:
                            self._queue_phrase(phrases, rest, latency)
                        await self.transport.send_json({"type": "agent_done", "text": event.text})
                        if event.handoff is not None:
                            await self.transport.send_json(
                                {
                                    "type": "handoff",
                                    "summary": event.handoff.model_dump(mode="json"),
                                }
                            )
            phrases.put_nowait(None)
            await speaker
            latency.mark("done")
            self.stats.add(latency)
            await self.transport.send_json(
                {
                    "type": "latency",
                    "turn": latency.as_dict(),
                    "filler": latency.used_filler,
                    "session": self.stats.summary(),
                }
            )
        except Exception:
            log.exception("turn failed")
            await self.transport.send_json({"type": "error", "message": "turn failed"})
        finally:
            speaker.cancel()
            with contextlib.suppress(Exception):
                await self.transport.send_json({"type": "state", "value": "idle"})

    def _queue_phrase(
        self, phrases: asyncio.Queue[str | None], phrase: str, latency: TurnLatency
    ) -> None:
        latency.mark("first_phrase")
        phrases.put_nowait(phrase)

    async def _say_greeting(self) -> None:
        self._playback = []
        await self.transport.send_json({"type": "agent_text", "delta": GREETING})
        await self.transport.send_json({"type": "agent_done", "text": GREETING})
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        queue.put_nowait(GREETING)
        queue.put_nowait(None)
        await self._speak(queue, TurnLatency())

    # --- audio out -------------------------------------------------------------

    async def _speak(self, phrases: asyncio.Queue[str | None], latency: TurnLatency) -> None:
        while (phrase := await phrases.get()) is not None:
            if self.tts is None:
                continue
            latency.mark("tts_request")
            try:
                if phrase == FILLER and (cached := self._cached_filler()):
                    await self._send_audio(cached, latency, phrase)
                    continue
                text = prepare_for_speech(phrase)
                if text:
                    async with aclosing(self.tts.synthesize(text)) as chunks:
                        async for chunk in chunks:
                            await self._send_audio(chunk, latency, text)
            except TTSError as exc:
                log.warning("TTS failed: %s", exc)
                await self.transport.send_json({"type": "error", "message": "speech output failed"})

    async def _send_audio(self, pcm: bytes, latency: TurnLatency, phrase: str) -> None:
        latency.mark("first_audio")
        await self.transport.send_bytes(pcm)
        assert self.tts is not None
        start = max(time.perf_counter(), self._speaking_until)
        self._speaking_until = start + pcm_seconds(len(pcm), self.tts.sample_rate)
        if self._playback and self._playback[-1][0] is phrase:
            self._playback[-1] = (phrase, self._playback[-1][1], self._speaking_until)
        else:
            self._playback.append((phrase, start, self._speaking_until))

    def _cached_filler(self) -> bytes | None:
        task = self._filler_pcm
        if task is None or not task.done() or task.cancelled() or task.exception():
            return None
        return task.result()

    async def _synthesize_all(self, text: str) -> bytes:
        assert self.tts is not None
        async with aclosing(self.tts.synthesize(text)) as chunks:
            return b"".join([chunk async for chunk in chunks])
