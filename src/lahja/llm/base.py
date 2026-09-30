"""Provider-neutral chat types and the streaming LLM interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass
class UserMessage:
    text: str


@dataclass
class AssistantMessage:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Provider-native content, replayed verbatim (e.g. Claude thinking blocks).
    raw: Any = None


@dataclass
class ToolResultsMessage:
    results: list[ToolResult]


Message = UserMessage | AssistantMessage | ToolResultsMessage


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCallStarted:
    name: str


@dataclass
class LLMResponse:
    message: AssistantMessage
    stop_reason: str
    usage: dict[str, int] = field(default_factory=dict)


LLMEvent = TextDelta | ToolCallStarted | LLMResponse


class LLMError(Exception):
    """The provider failed (network, auth, rate limit, server error)."""


class LLMClient(ABC):
    """Streams one model response. The final event is always an `LLMResponse`."""

    #: False when the client has no credentials; every request will raise `LLMError`.
    ready: bool = True

    @abstractmethod
    def stream(
        self,
        *,
        system: Sequence[str],
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AsyncGenerator[LLMEvent, None]:
        """`system[0]` is static and cacheable; later entries may vary per session."""

    async def warm(self, *, system: Sequence[str], tools: Sequence[ToolSpec]) -> None:  # noqa: B027
        """Optionally prefill the provider's prompt cache before the first turn (default: no-op)."""
