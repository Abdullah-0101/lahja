"""A fresh, deterministic clinic for each scenario."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from evals.runner.scenario import Scenario
from lahja.booking import SqlCalendar, build_calendar, catalog
from lahja.booking.seed import at
from lahja.llm.agent import Agent
from lahja.llm.base import LLMClient
from lahja.tools.executor import ToolExecutor

HORIZON_DAYS = 30


@dataclass
class World:
    calendar: SqlCalendar
    now: datetime
    setup_refs: dict[str, tuple[str, datetime]]  # ref -> (doctor, start) at setup time

    def agent(self, llm: LLMClient) -> Agent:
        tools = ToolExecutor(self.calendar, now=self.now, horizon_days=HORIZON_DAYS)
        return Agent(llm, tools, now=self.now)


def build_world(scenario: Scenario) -> World:
    calendar = build_calendar(
        "sqlite://", first_day=scenario.now.date(), horizon_days=HORIZON_DAYS + 1
    )
    setup_refs: dict[str, tuple[str, datetime]] = {}
    for a in scenario.setup.appointments:
        start = at(datetime.fromisoformat(a.date).date(), a.time)
        calendar.book(
            patient_name=a.patient_name,
            doctor_id=a.doctor,
            start=start,
            service=a.service,
            ref=a.ref,
        )
        setup_refs[a.ref] = (a.doctor, start)
    for index, b in enumerate(scenario.setup.blocked):
        start = at(datetime.fromisoformat(b.date).date(), b.time)
        ref = f"B{index:03d}"
        service = catalog.get_doctor(b.doctor).services[0]
        calendar.book(
            patient_name="محجوز", doctor_id=b.doctor, start=start, service=service, ref=ref
        )
        setup_refs[ref] = (b.doctor, start)
    return World(calendar, scenario.now, setup_refs)
