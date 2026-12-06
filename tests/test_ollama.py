"""OllamaLLM against a mocked `/api/chat` (no server needed)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from lahja.config import Settings
from lahja.llm.base import (
    AssistantMessage,
    LLMError,
    LLMEvent,
    LLMResponse,
    TextDelta,
    ToolCall,
    ToolCallStarted,
    ToolResult,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)
from lahja.llm.ollama import OllamaLLM
from lahja.providers import create_llm

TOOLS = [ToolSpec("check_availability", "Free slots", {"type": "object", "properties": {}})]


def ndjson(*chunks: dict[str, Any]) -> bytes:
    return b"".join(json.dumps(c, ensure_ascii=False).encode() + b"\n" for c in chunks)


def make_llm(
    handler: Callable[[httpx2.Request], httpx2.Response],
) -> tuple[OllamaLLM, list[dict[str, Any]]]:
    bodies: list[dict[str, Any]] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return handler(request)

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(record))
    llm = OllamaLLM(
        base_url="http://ollama.test/",
        model="gemma4:12b",
        num_ctx=16_384,
        max_tokens=512,
        client=client,
    )
    return llm, bodies


async def collect(llm: OllamaLLM, messages: list[Any]) -> list[LLMEvent]:
    return [
        e async for e in llm.stream(system=["static", "session"], messages=messages, tools=TOOLS)
    ]


async def test_streams_text_and_reports_usage() -> None:
    body = ndjson(
        {"message": {"role": "assistant", "content": "هلا "}, "done": False},
        {"message": {"role": "assistant", "content": "وغلا"}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
         "prompt_eval_count": 1200, "eval_count": 9},
    )  # fmt: skip
    llm, bodies = make_llm(lambda _: httpx2.Response(200, content=body))

    events = await collect(llm, [UserMessage("السلام عليكم")])

    assert [e.text for e in events if isinstance(e, TextDelta)] == ["هلا ", "وغلا"]
    final = events[-1]
    assert isinstance(final, LLMResponse)
    assert final.message.text == "هلا وغلا"
    assert final.stop_reason == "end_turn"
    assert final.usage == {"input_tokens": 1200, "output_tokens": 9}

    sent = bodies[0]
    assert sent["model"] == "gemma4:12b"
    assert sent["stream"] is True and sent["think"] is False
    assert sent["options"] == {"num_ctx": 16_384, "num_predict": 512}
    assert sent["messages"][0] == {"role": "system", "content": "static\n\nsession"}
    assert sent["tools"][0]["function"]["name"] == "check_availability"
    assert sent["tools"][0]["function"]["parameters"] == TOOLS[0].input_schema


async def test_parses_tool_calls() -> None:
    call = {"function": {"name": "check_availability", "arguments": {"date": "2026-10-05"}}}
    encoded = {"function": {"name": "check_availability", "arguments": '{"date": "2026-10-06"}'}}
    body = ndjson(
        {"message": {"role": "assistant", "content": "", "tool_calls": [call, encoded]},
         "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"},
    )  # fmt: skip
    llm, _ = make_llm(lambda _: httpx2.Response(200, content=body))

    events = await collect(llm, [UserMessage("أبي موعد بكرة")])

    assert [e.name for e in events if isinstance(e, ToolCallStarted)] == ["check_availability"] * 2
    final = events[-1]
    assert isinstance(final, LLMResponse)
    assert final.stop_reason == "tool_use"
    assert [c.arguments for c in final.message.tool_calls] == [
        {"date": "2026-10-05"},
        {"date": "2026-10-06"},
    ]
    ids = {c.id for c in final.message.tool_calls}
    assert len(ids) == 2 and all(ids)


async def test_history_includes_tool_calls_and_named_results() -> None:
    body = ndjson({"message": {"role": "assistant", "content": "تمام"}, "done": True})
    llm, bodies = make_llm(lambda _: httpx2.Response(200, content=body))
    call = ToolCall("call_1", "check_availability", {"date": "2026-10-05"})
    history = [
        UserMessage("أبي موعد بكرة"),
        AssistantMessage("", [call]),
        ToolResultsMessage(
            [ToolResult("call_1", '{"slots": []}'), ToolResult("call_1", "bad", is_error=True)]
        ),
    ]

    await collect(llm, history)

    sent = bodies[0]["messages"]
    assert sent[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_1", "function": {"name": "check_availability",
                                          "arguments": {"date": "2026-10-05"}}}
        ],
    }  # fmt: skip
    assert sent[3]["role"] == "tool" and sent[3]["tool_name"] == "check_availability"
    assert sent[3]["content"] == '{"slots": []}'
    assert sent[4]["content"] == "ERROR: bad"


async def test_length_stop_maps_to_max_tokens() -> None:
    body = ndjson({"message": {"content": "..."}, "done": True, "done_reason": "length"})
    llm, _ = make_llm(lambda _: httpx2.Response(200, content=body))
    final = (await collect(llm, [UserMessage("هلا")]))[-1]
    assert isinstance(final, LLMResponse) and final.stop_reason == "max_tokens"


async def test_http_status_error_raises_llm_error() -> None:
    llm, _ = make_llm(lambda _: httpx2.Response(404, text='{"error":"model not found"}'))
    with pytest.raises(LLMError, match="404"):
        await collect(llm, [UserMessage("هلا")])


async def test_stream_error_chunk_raises_llm_error() -> None:
    body = ndjson({"error": "out of memory"})
    llm, _ = make_llm(lambda _: httpx2.Response(200, content=body))
    with pytest.raises(LLMError, match="out of memory"):
        await collect(llm, [UserMessage("هلا")])


async def test_unreachable_server_raises_llm_error() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    llm, _ = make_llm(refuse)
    with pytest.raises(LLMError, match="failed"):
        await collect(llm, [UserMessage("هلا")])


async def test_warm_loads_the_model() -> None:
    llm, bodies = make_llm(lambda _: httpx2.Response(200, json={"done": True}))
    await llm.warm(system=["static"], tools=TOOLS)
    assert bodies == [{"model": "gemma4:12b", "messages": [], "keep_alive": "30m"}]


def test_factory_selects_ollama() -> None:
    settings = Settings(_env_file=None, llm_provider="ollama", ollama_model="qwen3:14b")  # type: ignore[call-arg]
    llm = create_llm(settings)
    assert isinstance(llm, OllamaLLM) and llm.ready
    assert settings.llm_label == "ollama/qwen3:14b"
