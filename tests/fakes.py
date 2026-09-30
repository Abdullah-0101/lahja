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
