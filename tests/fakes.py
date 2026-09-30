"""Test doubles for providers."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any

from lahja.llm.base import (
    AssistantMessage,
    LLMClient,
    LLMEvent,
    LLMResponse,
    Message,
    TextDelta,
    ToolCall,
    ToolCallStarted,
    ToolSpec,
)
from lahja.stt.base import QueuedSTTStream, STTProvider, STTStream
from lahja.tts.base import TTSProvider

_ids = itertools.count(1)


@dataclass
class Reply:
    """One scripted model response."""

    text: str = ""
    tools: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    stop_reason: str | None = None
    chunk_delay: float = 0.0


class ScriptedLLM(LLMClient):
    """Plays back `Reply` objects in order and records the history it was shown."""

    def __init__(self, replies: Sequence[Reply]) -> None:
        self.replies = list(replies)
        self.seen: list[list[Message]] = []

    async def stream(
        self, *, system: Sequence[str], messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> AsyncGenerator[LLMEvent, None]:
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        for word in reply.text.split(" ") if reply.text else []:
            await asyncio.sleep(reply.chunk_delay)
            yield TextDelta(word + " ")
        calls = [ToolCall(f"call_{next(_ids)}", name, args) for name, args in reply.tools]
        for call in calls:
            yield ToolCallStarted(call.name)
        stop = reply.stop_reason or ("tool_use" if calls else "end_turn")
        yield LLMResponse(AssistantMessage(reply.text.strip(), calls), stop)


class FakeTTS(TTSProvider):
    """Returns 100 ms of silence per phrase and records what it was asked to say."""

    sample_rate = 16_000

    def __init__(self, delay: float = 0.0) -> None:
        self.phrases: list[str] = []
        self.delay = delay

    async def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        self.phrases.append(text)
        for _ in range(2):
            await asyncio.sleep(self.delay)
            yield b"\x00\x00" * 800

    async def aclose(self) -> None:
        pass


class FakeSTTStream(QueuedSTTStream):
    def __init__(self) -> None:
        super().__init__()
        self.audio = bytearray()

    async def send_audio(self, pcm: bytes) -> None:
        self.audio += pcm

    async def close(self) -> None:
        self.finish()


class FakeSTT(STTProvider):
    """Hands out one stream; tests push transcript events into it."""

    def __init__(self, emits_partials: bool = True) -> None:
        self.emits_partials = emits_partials
        self.stream: FakeSTTStream | None = None

    async def open_stream(self, *, sample_rate: int, phrases: Sequence[str] = ()) -> STTStream:
        self.stream = FakeSTTStream()
        return self.stream


class RecordingTransport:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.audio: list[bytes] = []
        self._changed = asyncio.Event()

    async def send_json(self, data: dict[str, Any]) -> None:
        self.events.append(data)
        self._changed.set()

    async def send_bytes(self, data: bytes) -> None:
        self.audio.append(data)
        self._changed.set()

    async def wait_for_audio(self, chunks: int, seconds: float = 2.0) -> None:
        async def _wait() -> None:
            while len(self.audio) < chunks:
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(_wait(), seconds)

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == kind]

    async def wait_for(self, kind: str, count: int = 1, seconds: float = 2.0) -> dict[str, Any]:
        async def _wait() -> dict[str, Any]:
            while len(self.of_type(kind)) < count:
                self._changed.clear()
                await self._changed.wait()
            return self.of_type(kind)[count - 1]

        return await asyncio.wait_for(_wait(), seconds)
