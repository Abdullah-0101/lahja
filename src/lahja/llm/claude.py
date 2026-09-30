"""`LLMClient` backed by the Claude Messages API (streaming, tools, prompt caching)."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from typing import Any, Literal

import anthropic

from lahja.llm.base import (
    AssistantMessage,
    LLMClient,
    LLMError,
    LLMEvent,
    LLMResponse,
    Message,
    TextDelta,
    ToolCall,
    ToolCallStarted,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)

# Re-runs a classifier-declined request on Anthropic's recommended fallback model, so a
# false positive never ends a call.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ClaudeLLM(LLMClient):
    def __init__(self, *, api_key: str | None, model: str, effort: Effort, max_tokens: int) -> None:
        client = anthropic.AsyncAnthropic(api_key=api_key, timeout=30.0, max_retries=2)
        # Without any credentials, fail each request cleanly instead of failing at startup.
        has_credentials = any((client.api_key, client.auth_token, client.credentials))
        self._client = client if has_credentials else None
        self.ready = has_credentials
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens

    async def stream(
        self,
        *,
        system: Sequence[str],
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AsyncGenerator[LLMEvent, None]:
        if self._client is None:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        try:
            async with self._client.beta.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                system=_system_blocks(system),  # type: ignore[arg-type]
                messages=[_to_api(m) for m in messages],  # type: ignore[misc]
                tools=_tool_params(tools),  # type: ignore[arg-type]
                output_config={"effort": self._effort},
                cache_control={"type": "ephemeral"},
                betas=[_FALLBACK_BETA],
                fallbacks="default",
            ) as stream:
                async for event in stream:
                    if event.type == "text":
                        yield TextDelta(event.text)
                    elif (
                        event.type == "content_block_start"
                        and event.content_block.type == "tool_use"
                    ):
                        yield ToolCallStarted(event.content_block.name)
                final = await stream.get_final_message()
        except anthropic.APIError as exc:
            raise LLMError(str(exc)) from exc

        text = "".join(b.text for b in final.content if b.type == "text")
        calls = [
            ToolCall(b.id, b.name, dict(b.input)) for b in final.content if b.type == "tool_use"
        ]
        usage = final.usage
        yield LLMResponse(
            message=AssistantMessage(text=text, tool_calls=calls, raw=final.content),
            stop_reason=final.stop_reason or "end_turn",
            usage={
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_input_tokens": usage.cache_read_input_tokens or 0,
                "cache_creation_input_tokens": usage.cache_creation_input_tokens or 0,
            },
        )

    async def warm(self, *, system: Sequence[str], tools: Sequence[ToolSpec]) -> None:
        """Write the tools + static system prompt to the prompt cache (`max_tokens=0`).

        Fired at call start, so the caller's first turn reads a warm cache instead of
        paying the cold prefill. Same model, tools, and effort as real turns; the
        breakpoint sits on the shared static block, never on the placeholder message.
        """
        if self._client is None:
            return
        try:
            await self._client.messages.create(  # type: ignore[call-overload]
                model=self._model,
                max_tokens=0,
                system=_system_blocks(system[:1]),
                messages=[{"role": "user", "content": "warmup"}],
                tools=_tool_params(tools),
                output_config={"effort": self._effort},
            )
        except anthropic.APIError as exc:
            raise LLMError(str(exc)) from exc


def _system_blocks(system: Sequence[str]) -> list[dict[str, Any]]:
    """Static block (cache breakpoint) first, then per-session blocks."""
    return [
        {"type": "text", "text": system[0], "cache_control": {"type": "ephemeral"}},
        *({"type": "text", "text": text} for text in system[1:]),
    ]


def _tool_params(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    # Tool inputs here are tiny, so eager input streaming buys nothing; strict mode
    # guarantees schema-valid arguments instead.
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema,
         "strict": True}
        for t in tools
    ]  # fmt: skip


def _to_api(message: Message) -> dict[str, Any]:
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.text}
    if isinstance(message, ToolResultsMessage):
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": r.call_id,
                    "content": r.content,
                    "is_error": r.is_error,
                }
                for r in message.results
            ],
        }
    if message.raw is not None:
        return {"role": "assistant", "content": message.raw}
    content: list[dict[str, Any]] = [{"type": "text", "text": message.text}] if message.text else []
    content += [
        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
        for c in message.tool_calls
    ]
    return {"role": "assistant", "content": content}
