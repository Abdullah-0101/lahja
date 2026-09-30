"""Result records shared by the text and audio runners."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from evals.metrics.scoring import Grade, grade
from evals.runner.scenario import Scenario
from evals.runner.world import World
from lahja.llm.agent import Agent


@dataclass
class TurnRecord:
    user: str
    reply: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    latency: dict[str, float | None] = field(default_factory=dict)
    heard: str | None = None  # audio mode: what STT recognized


@dataclass
class ScenarioResult:
    id: str
    category: str
    mode: Literal["text", "audio"]
    turns: list[TurnRecord]
    grade: Grade
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None and self.grade.success

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "mode": self.mode,
            "success": self.success,
            "error": self.error,
            "slot_accuracy": self.grade.slot_accuracy,
            "tool_accuracy": self.grade.tool_accuracy,
            "failures": self.grade.failures(),
            "turns": [asdict(t) for t in self.turns],
        }


def finish(
    scenario: Scenario,
    mode: Literal["text", "audio"],
    world: World,
    agent: Agent,
    turns: list[TurnRecord],
    error: str | None,
) -> ScenarioResult:
    """Grade the final state of the world against the scenario's expectations."""
    everything = world.calendar.all_appointments()
    result = grade(
        scenario,
        active=[a for a in everything if a.status == "booked"],
        cancelled_refs={a.ref for a in everything if a.status == "cancelled"},
        setup_refs=world.setup_refs,
        tools_called=[o.name for o in agent.tools.log],
        replies=[t.reply for t in turns],
        handoff=agent.tools.handoff,
    )
    return ScenarioResult(scenario.id, scenario.category, mode, turns, result, error)
