"""Scenario schema (one JSON object per line in evals/scenarios/*.jsonl) and loader."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCENARIO_DIR = Path(__file__).resolve().parents[1] / "scenarios"
DEFAULT_NOW = datetime(2026, 10, 4, 10, 0)  # Sunday morning

Category = Literal[
    "booking",
    "reschedule",
    "cancel",
    "faq",
    "correction",
    "dialect",
    "code_switching",
    "noisy",
    "handoff",
    "safety",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Turn(_Model):
    text: str
    confidence: float | None = None


class SetupAppointment(_Model):
    patient_name: str
    doctor: str
    date: str
    time: str
    service: str
    ref: str


class BlockedSlot(_Model):
    doctor: str
    date: str
    time: str


class Setup(_Model):
    appointments: list[SetupAppointment] = Field(default_factory=list)
    blocked: list[BlockedSlot] = Field(default_factory=list)


class ExpectedAppointment(_Model):
    patient_name: str | list[str]  # acceptable spellings
    date: str
    time: str
    service: str | None = None
    doctor: str | None = None


class Expect(_Model):
    # Active appointments created or moved during the run (exact set).
    appointments: list[ExpectedAppointment] = Field(default_factory=list)
    cancelled_refs: list[str] = Field(default_factory=list)
    # Setup appointments that must still be active and untouched.
    unchanged_refs: list[str] = Field(default_factory=list)
    tools_required: list[str] = Field(default_factory=list)
    tools_forbidden: list[str] = Field(default_factory=list)
    # None: don't care. False: no handoff. list: handoff with one of these reasons.
    handoff: bool | list[str] | None = False
    # Each inner list is "any of"; all groups must match somewhere in the agent's replies.
    reply_contains: list[list[str]] = Field(default_factory=list)
    reply_excludes: list[str] = Field(default_factory=list)


class Scenario(_Model):
    id: str
    category: Category
    description: str
    now: datetime = DEFAULT_NOW
    setup: Setup = Field(default_factory=Setup)
    turns: list[Turn]
    expect: Expect
    audio: bool = False
    noise_snr_db: float | None = None

    @field_validator("turns", mode="before")
    @classmethod
    def _plain_turns(cls, value: list[object]) -> list[object]:
        return [{"text": t} if isinstance(t, str) else t for t in value]


def load_scenarios(directory: Path = SCENARIO_DIR) -> list[Scenario]:
    scenarios = []
    for path in sorted(directory.glob("*.jsonl")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip():
                try:
                    scenarios.append(Scenario.model_validate_json(line))
                except ValueError as exc:
                    raise ValueError(f"{path.name}:{number}: {exc}") from exc
    ids = [s.id for s in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scenario ids")
    return scenarios
