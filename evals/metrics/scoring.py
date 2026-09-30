"""Deterministic grading of a finished scenario run: no LLM judge."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evals.runner.scenario import ExpectedAppointment, Scenario
from lahja.booking.calendar import Appointment
from lahja.handoff.summary import HandoffSummary
from lahja.normalization.text import normalize_arabic, normalize_name


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Grade:
    success: bool
    checks: list[Check]
    slot_accuracy: float | None  # mean share of (name, date, time) correct; None if N/A
    tool_accuracy: bool
    tools_called: list[str] = field(default_factory=list)

    def failures(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.passed]


def _names(expected: ExpectedAppointment) -> list[str]:
    names = expected.patient_name
    return [normalize_name(n) for n in ([names] if isinstance(names, str) else names)]


def _slot_fields(expected: ExpectedAppointment, actual: Appointment) -> dict[str, bool]:
    key = normalize_name(actual.patient_name)
    return {
        "name": any(key == n or set(n.split()) <= set(key.split()) for n in _names(expected)),
        "date": actual.start.date().isoformat() == expected.date,
        "time": actual.start.strftime("%H:%M") == expected.time,
    }


def _matches(expected: ExpectedAppointment, actual: Appointment) -> bool:
    return (
        all(_slot_fields(expected, actual).values())
        and (expected.service is None or expected.service == actual.service)
        and (expected.doctor is None or expected.doctor == actual.doctor_id)
    )


def changed_appointments(
    active: list[Appointment], setup_refs: dict[str, Any]
) -> list[Appointment]:
    """Active appointments created during the run, or setup ones that were moved."""
    out = []
    for appt in active:
        original = setup_refs.get(appt.ref)
        if original is None or original != (appt.doctor_id, appt.start):
            out.append(appt)
    return out


def grade(
    scenario: Scenario,
    *,
    active: list[Appointment],
    cancelled_refs: set[str],
    setup_refs: dict[str, Any],
    tools_called: list[str],
    replies: list[str],
    handoff: HandoffSummary | None,
) -> Grade:
    expect = scenario.expect
    checks: list[Check] = []
    changed = changed_appointments(active, setup_refs)

    unmatched = list(changed)
    for expected in expect.appointments:
        hit = next((a for a in unmatched if _matches(expected, a)), None)
        checks.append(Check(f"appointment {expected.date} {expected.time}", hit is not None,
                            f"got {[_describe(a) for a in changed]}"))  # fmt: skip
        if hit is not None:
            unmatched.remove(hit)
    checks.append(Check("no unexpected bookings or moves", not unmatched,
                        f"unexpected {[_describe(a) for a in unmatched]}"))  # fmt: skip

    for ref in expect.cancelled_refs:
        checks.append(Check(f"cancelled {ref}", ref in cancelled_refs))
    active_refs = {a.ref for a in active}
    for ref in expect.unchanged_refs:
        untouched = ref in active_refs and all(a.ref != ref for a in changed)
        checks.append(Check(f"unchanged {ref}", untouched))

    called = set(tools_called)
    missing = [t for t in expect.tools_required if t not in called]
    forbidden = [t for t in expect.tools_forbidden if t in called]
    tool_ok = not missing and not forbidden
    checks.append(Check("tool calls", tool_ok, f"missing {missing}, forbidden {forbidden}"))

    if expect.handoff is False:
        checks.append(Check("no handoff", handoff is None, handoff.reason if handoff else ""))
    elif isinstance(expect.handoff, list):
        ok = handoff is not None and (not expect.handoff or handoff.reason in expect.handoff)
        checks.append(Check("handoff", ok, handoff.reason if handoff else "none"))

    said = normalize_arabic(" ".join(replies))
    for group in expect.reply_contains:
        found = any(normalize_arabic(option) in said for option in group)
        checks.append(Check(f"reply mentions {group[0]}", found))
    for banned in expect.reply_excludes:
        checks.append(Check(f"reply avoids {banned}", normalize_arabic(banned) not in said))

    return Grade(
        success=all(c.passed for c in checks),
        checks=checks,
        slot_accuracy=_slot_accuracy(expect.appointments, changed),
        tool_accuracy=tool_ok,
        tools_called=tools_called,
    )


def _slot_accuracy(expected: list[ExpectedAppointment], changed: list[Appointment]) -> float | None:
    if not expected:
        return None
    scores = []
    for e in expected:
        best = max((sum(_slot_fields(e, a).values()) for a in changed), default=0)
        scores.append(best / 3)
    return sum(scores) / len(scores)


def _describe(appt: Appointment) -> str:
    return f"{appt.patient_name} {appt.start:%Y-%m-%d %H:%M} {appt.service} {appt.doctor_id}"
