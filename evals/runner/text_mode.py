"""Text mode: scripted caller turns go straight to the agent (no audio)."""

from __future__ import annotations

import time
from contextlib import aclosing

from evals.runner.results import ScenarioResult, TurnRecord, finish
from evals.runner.scenario import Scenario
from evals.runner.world import build_world
from lahja.llm.agent import ToolActivity, TurnDone, TurnInput
from lahja.llm.base import LLMClient, TextDelta
from lahja.pipeline.chunker import PhraseChunker


async def run_text(scenario: Scenario, llm: LLMClient) -> ScenarioResult:
    world = build_world(scenario)
    agent = world.agent(llm)
    turns: list[TurnRecord] = []
    error = None
    try:
        for turn in scenario.turns:
            record = TurnRecord(user=turn.text)
            chunker = PhraseChunker()
            start = time.perf_counter()
            marks: dict[str, float] = {}
            async with aclosing(agent.respond(TurnInput(turn.text, turn.confidence))) as events:
                async for event in events:
                    now = time.perf_counter()
                    if isinstance(event, TextDelta):
                        marks.setdefault("llm_ttft_ms", now)
                        if chunker.push(event.text):
                            marks.setdefault("llm_phrase_ms", now)
                    elif isinstance(event, ToolActivity):
                        record.tools.append({"name": event.name, "ok": not event.is_error})
                    elif isinstance(event, TurnDone):
                        record.reply = event.text
            marks.setdefault("llm_phrase_ms", marks.get("llm_ttft_ms", time.perf_counter()))
            marks["turn_ms"] = time.perf_counter()
            record.latency = {k: round((v - start) * 1000, 1) for k, v in marks.items()}
            turns.append(record)
            if agent.tools.handoff is not None:
                break  # the call is transferred; the rest of the script no longer applies
    except Exception as exc:  # record and grade whatever state was reached
        error = f"{type(exc).__name__}: {exc}"
    return finish(scenario, "text", world, agent, turns, error)
