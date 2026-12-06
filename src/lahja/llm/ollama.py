"""`LLMClient` backed by a local Ollama server (`/api/chat`, streaming, tool calling).

Free and offline: any Ollama model with the "tools" capability works. Whether the model
thinks is set by `OLLAMA_THINK` (on by default; see `Settings.ollama_think`).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator, Sequence
from typing import Any

import httpx2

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


class OllamaLLM(LLMClient):
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        num_ctx: int,
        max_tokens: int,
        think: bool = False,
        keep_alive: str = "30m",
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + "/api/chat"
        self._model = model
        self._think = think
        self._keep_alive = keep_alive
        # Ollama's default context window is small; a silently truncated prompt would drop
        # the system prompt and tools, so it is always set explicitly.
        self._options = {"num_ctx": num_ctx, "num_predict": max_tokens}
        # A cold model load can take a while; reading the stream has no fixed deadline.
        self._client = client or httpx2.AsyncClient(timeout=httpx2.Timeout(120.0, connect=5.0))

    async def stream(
        self,
        *,
        system: Sequence[str],
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AsyncGenerator[LLMEvent, None]:
        body = {
            "model": self._model,
            "messages": _to_api(system, messages),
            "tools": _tool_params(tools),
            "stream": True,
            "think": self._think,
            "keep_alive": self._keep_alive,
            "options": self._options,
        }
        text: list[str] = []
        calls: list[ToolCall] = []
        final: dict[str, Any] = {}
        try:
            async with self._client.stream("POST", self._url, json=body) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")[:300]
                    raise LLMError(f"Ollama {response.status_code}: {detail}")
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if error := chunk.get("error"):
                        raise LLMError(f"Ollama: {error}")
                    message = chunk.get("message") or {}
                    if content := message.get("content"):
                        text.append(content)
                        yield TextDelta(content)
                    for raw in message.get("tool_calls") or []:
                        call = _parse_call(raw)
                        calls.append(call)
                        yield ToolCallStarted(call.name)
                    if chunk.get("done"):
                        final = chunk
        except httpx2.HTTPError as exc:
            raise LLMError(f"Ollama request failed ({self._url}): {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"Ollama sent invalid JSON: {exc}") from exc

        if calls:
            stop_reason = "tool_use"
        elif final.get("done_reason") == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"
        yield LLMResponse(
            message=AssistantMessage(text="".join(text).strip(), tool_calls=calls),
            stop_reason=stop_reason,
            usage={
                "input_tokens": int(final.get("prompt_eval_count") or 0),
                "output_tokens": int(final.get("eval_count") or 0),
            },
        )

    async def warm(self, *, system: Sequence[str], tools: Sequence[ToolSpec]) -> None:
        """Load the model into GPU memory before the first turn (an empty chat loads it)."""
        body = {"model": self._model, "messages": [], "keep_alive": self._keep_alive}
        try:
            response = await self._client.post(self._url, json=body)
        except httpx2.HTTPError as exc:
            raise LLMError(f"Ollama request failed ({self._url}): {exc}") from exc
        if response.status_code != 200:
            raise LLMError(f"Ollama {response.status_code}: {response.text[:300]}")


def _parse_call(raw: dict[str, Any]) -> ToolCall:
    function = raw.get("function") or {}
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):  # some models send the arguments JSON-encoded
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    call_id = raw.get("id") or f"call_{uuid.uuid4().hex[:12]}"
    return ToolCall(str(call_id), str(function.get("name", "")), arguments)


def _tool_params(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def _to_api(system: Sequence[str], messages: Sequence[Message]) -> list[dict[str, Any]]:
    """One system message, then the history. Tool results carry the name of their tool."""
    out: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(system)}]
    names: dict[str, str] = {}
    for message in messages:
        if isinstance(message, UserMessage):
            out.append({"role": "user", "content": message.text})
        elif isinstance(message, ToolResultsMessage):
            for result in message.results:
                content = f"ERROR: {result.content}" if result.is_error else result.content
                out.append(
                    {
                        "role": "tool",
                        "content": content,
                        "tool_name": names.get(result.call_id, ""),
                        "tool_call_id": result.call_id,
                    }
                )
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": message.text}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {"id": c.id, "function": {"name": c.name, "arguments": c.arguments}}
                    for c in message.tool_calls
                ]
                names.update((c.id, c.name) for c in message.tool_calls)
            out.append(entry)
    return out
