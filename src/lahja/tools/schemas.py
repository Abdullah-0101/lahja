"""Tool argument models (validation) and the tool specs sent to the LLM (from the same models)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from lahja.handoff.summary import HandoffReason, Intent
from lahja.llm.base import ToolSpec
from lahja.tools.clinic_info import InfoTopic

ServiceCode = Literal[
    "checkup",
    "cleaning",
    "filling",
    "extraction",
    "whitening",
    "root_canal",
    "ortho_consult",
    "pediatric",
]

_DATE = "Date as YYYY-MM-DD. Use the resolved dates from the [context] hints."
_TIME = "Start time as HH:MM, 24-hour clock (e.g. 16:30)."
_CONFIRMED = (
    "false: get a readback to say to the caller. "
    "true: commit, only after the caller clearly agreed to that exact readback."
)
_NAME = "Caller's full name (first and family name) in Arabic script, as they said it."


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CheckAvailabilityArgs(_Args):
    date: str = Field(description=_DATE)
    time_from: str | None = Field(None, description="Earliest start time, HH:MM (optional).")
    time_to: str | None = Field(None, description="Latest start time, HH:MM (optional).")
    service: ServiceCode | None = Field(None, description="Service, if known.")
    doctor: str | None = Field(None, description="Doctor id such as dr_sara (optional).")


class BookAppointmentArgs(_Args):
    patient_name: str = Field(description=_NAME)
    date: str = Field(description=_DATE)
    time: str = Field(description=_TIME)
    service: ServiceCode = Field(description="Service to book.")
    doctor: str | None = Field(None, description="Doctor id, if the caller chose one.")
    phone: str | None = Field(None, description="Mobile number, only if the caller offered it.")
    confirmed: bool = Field(description=_CONFIRMED)


class RescheduleAppointmentArgs(_Args):
    patient_name: str = Field(description=_NAME)
    booking_ref: str | None = Field(None, description="4-digit booking number, if known.")
    current_date: str | None = Field(None, description="Date of the existing appointment.")
    new_date: str = Field(description=_DATE)
    new_time: str = Field(description=_TIME)
    doctor: str | None = Field(None, description="Doctor id, only if the caller asked to change.")
    confirmed: bool = Field(description=_CONFIRMED)


class CancelAppointmentArgs(_Args):
    patient_name: str = Field(description=_NAME)
    booking_ref: str | None = Field(None, description="4-digit booking number, if known.")
    date: str | None = Field(None, description="Date of the appointment, if the caller said it.")
    confirmed: bool = Field(description=_CONFIRMED)


class ClinicInfoArgs(_Args):
    topic: InfoTopic


class HandoffArgs(_Args):
    reason: HandoffReason
    intent: Intent
    summary: str = Field(
        description="2-3 sentences in Arabic for the human agent: what the caller wants, "
        "what was already done, and what is still pending."
    )
    patient_name: str | None = Field(None, description="Caller's name, if known.")


_TOOLS: list[tuple[str, str, type[_Args]]] = [
    (
        "check_availability",
        "List free appointment times on a date. Returns up to 8 times and, when the day is "
        "full or closed, the nearest alternatives. Always call this before offering times.",
        CheckAvailabilityArgs,
    ),
    (
        "book_appointment",
        "Book an appointment in two steps. First call with confirmed=false to receive a "
        "`readback`; say it to the caller. Only after they agree, call again with the same "
        "details and confirmed=true to commit and get the booking number.",
        BookAppointmentArgs,
    ),
    (
        "reschedule_appointment",
        "Move an existing appointment to a new date/time. Two steps like book_appointment.",
        RescheduleAppointmentArgs,
    ),
    (
        "cancel_appointment",
        "Cancel an existing appointment. Two steps like book_appointment.",
        CancelAppointmentArgs,
    ),
    (
        "get_clinic_info",
        "Clinic facts: hours, location, services, prices, insurance, payment, parking, "
        "cancellation policy, doctors, first visit.",
        ClinicInfoArgs,
    ),
    (
        "handoff_to_human",
        "Transfer the caller to a human colleague with a structured summary. Use for explicit "
        "requests for a person, frustration, repeated misunderstanding, emergencies, or "
        "anything outside booking and clinic information.",
        HandoffArgs,
    ),
]

ARG_MODELS: dict[str, type[_Args]] = {name: model for name, _, model in _TOOLS}


def _clean(schema: Any) -> Any:
    """Drop pydantic noise (titles, null defaults) and collapse `X | None` to `X`."""
    if isinstance(schema, dict):
        options = schema.get("anyOf")
        if options and {"type": "null"} in options and len(options) == 2:
            (inner,) = [o for o in options if o != {"type": "null"}]
            merged = {**{k: v for k, v in schema.items() if k != "anyOf"}, **inner}
            return _clean(merged)
        return {k: _clean(v) for k, v in schema.items() if k not in ("title", "default")}
    if isinstance(schema, list):
        return [_clean(v) for v in schema]
    return schema


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(name, description, _clean(model.model_json_schema()))
    for name, description, model in _TOOLS
]
