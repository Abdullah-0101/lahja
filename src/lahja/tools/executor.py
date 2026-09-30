"""Executes tool calls against the calendar and tracks per-conversation tool state."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Literal

from pydantic import ValidationError

from lahja.booking import catalog
from lahja.booking.calendar import Appointment, BookingError, CalendarBackend, Slot
from lahja.handoff.summary import HandoffSummary, caller_message
from lahja.llm.base import ToolCall, ToolResult
from lahja.normalization.dates import format_date, parse_date, spoken_date
from lahja.normalization.numbers import digits_spoken
from lahja.normalization.text import normalize_name
from lahja.normalization.times import parse_time, spoken_time
from lahja.tools.clinic_info import CLINIC_INFO
from lahja.tools.schemas import (
    ARG_MODELS,
    BookAppointmentArgs,
    CancelAppointmentArgs,
    CheckAvailabilityArgs,
    ClinicInfoArgs,
    HandoffArgs,
    RescheduleAppointmentArgs,
)

MIN_LEAD = timedelta(minutes=30)
MAX_TIMES = 8


class ToolError(Exception):
    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.payload = {"error": code, "message": message, **extra}


@dataclass
class Pending:
    """A readback given to the caller that is awaiting their confirmation."""

    kind: Literal["book", "reschedule", "cancel"]
    details: dict[str, str]


@dataclass
class ToolOutcome:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    is_error: bool


@dataclass
class ToolExecutor:
    """One instance per conversation. `now` is naive clinic-local time."""

    calendar: CalendarBackend
    now: datetime
    horizon_days: int = 30
    pending: Pending | None = None
    handoff: HandoffSummary | None = None
    log: list[ToolOutcome] = field(default_factory=list)
    caller_turns: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)

    @property
    def today(self) -> date:
        return self.now.date()

    def execute(self, call: ToolCall) -> ToolResult:
        """Validate and run one tool call; failures become `is_error` results, never exceptions."""
        model = ARG_MODELS.get(call.name)
        try:
            if model is None:
                raise ToolError("unknown_tool", f"No tool named {call.name}")
            try:
                args = model.model_validate(call.arguments)
            except ValidationError as exc:
                raise ToolError("invalid_arguments", str(exc)) from exc
            result = getattr(self, f"_{call.name}")(args)
            is_error = False
        except ToolError as exc:
            result, is_error = exc.payload, True
        except BookingError as exc:
            result, is_error = {"error": exc.code, "message": str(exc)}, True
        self.log.append(ToolOutcome(call.name, call.arguments, result, is_error))
        return ToolResult(call.id, json.dumps(result, ensure_ascii=False), is_error)

    # --- tools -------------------------------------------------------------

    def _check_availability(self, a: CheckAvailabilityArgs) -> dict[str, Any]:
        day = self._date(a.date)
        start = self._time(a.time_from) if a.time_from else None
        end = self._time(a.time_to) if a.time_to else None
        service = catalog.resolve_service(a.service)
        doctor = self._doctor(a.doctor, service.code if service else None)
        slots = self._free(day, doctor, service, start, end)
        result: dict[str, Any] = {
            "date": day.isoformat(),
            "day": format_date(day),
            "closed": day.weekday() in catalog.CLOSED_WEEKDAYS,
            "times": _group_times(slots),
        }
        if not slots:
            result["alternatives"] = self._alternatives(day, doctor, service, start, end)
        return result

    def _book_appointment(self, a: BookAppointmentArgs) -> dict[str, Any]:
        name = _clean_name(a.patient_name)
        start = datetime.combine(self._date(a.date), self._time(a.time))
        self._check_bookable(start)
        service = catalog.get_service(a.service)
        doctor = self._pick_doctor(start, service.code, a.doctor)
        details = {
            "patient": normalize_name(name),
            "start": start.isoformat(),
            "service": service.code,
            "doctor": doctor.id,
        }
        readback = (
            f"بحجز لك {service.name_ar} عند {doctor.spoken_ar} {self._say(start)}، "
            f"باسم {name}. أأكد الحجز؟"
        )
        if not a.confirmed or not self._matches("book", details):
            return self._propose("book", details, readback, confirmed_requested=a.confirmed)
        appt = self.calendar.book(
            patient_name=name, doctor_id=doctor.id, start=start, service=service.code, phone=a.phone
        )
        self.pending = None
        return {
            "status": "booked",
            "booking_ref": appt.ref,
            "booking_ref_spoken": digits_spoken(appt.ref),
            "appointment": self._describe(appt),
        }

    def _reschedule_appointment(self, a: RescheduleAppointmentArgs) -> dict[str, Any]:
        current_day = self._date(a.current_date) if a.current_date else None
        appt = self._find(a.patient_name, a.booking_ref, current_day)
        start = datetime.combine(self._date(a.new_date), self._time(a.new_time))
        self._check_bookable(start)
        doctor = self._pick_doctor(start, appt.service, a.doctor, prefer=appt.doctor_id)
        details = {"ref": appt.ref, "start": start.isoformat(), "doctor": doctor.id}
        readback = (
            f"بغيّر موعدك من {self._say(appt.start)} إلى {self._say(start)} "
            f"عند {doctor.spoken_ar}. أأكد التغيير؟"
        )
        if not a.confirmed or not self._matches("reschedule", details):
            return self._propose("reschedule", details, readback, confirmed_requested=a.confirmed)
        moved = self.calendar.reschedule(appt.ref, doctor_id=doctor.id, start=start)
        self.pending = None
        return {
            "status": "rescheduled",
            "booking_ref": moved.ref,
            "booking_ref_spoken": digits_spoken(moved.ref),
            "appointment": self._describe(moved),
        }

    def _cancel_appointment(self, a: CancelAppointmentArgs) -> dict[str, Any]:
        day = self._date(a.date) if a.date else None
        appt = self._find(a.patient_name, a.booking_ref, day)
        details = {"ref": appt.ref}
        service = catalog.get_service(appt.service)
        readback = f"بلغي موعد {service.name_ar} {self._say(appt.start)}. أأكد الإلغاء؟"
        if not a.confirmed or not self._matches("cancel", details):
            return self._propose("cancel", details, readback, confirmed_requested=a.confirmed)
        self.calendar.cancel(appt.ref)
        self.pending = None
        return {"status": "cancelled", "booking_ref": appt.ref}

    def _get_clinic_info(self, a: ClinicInfoArgs) -> dict[str, Any]:
        return {"topic": a.topic, "answer": CLINIC_INFO[a.topic]}

    def _handoff_to_human(self, a: HandoffArgs) -> dict[str, Any]:
        self.handoff = HandoffSummary(
            reason=a.reason,
            priority="urgent" if a.reason == "emergency" else "normal",
            intent=a.intent,
            summary=a.summary,
            patient_name=a.patient_name,
            pending_request=(
                {"action": self.pending.kind, **self.pending.details} if self.pending else None
            ),
            signals=list(dict.fromkeys(self.signals)),
            recent_caller_turns=self.caller_turns[-4:],
            created_at=self.now,
        )
        return {
            "status": "handed_off",
            "handoff_id": self.handoff.id,
            "message_for_caller": caller_message(a.reason),
        }

    # --- helpers -----------------------------------------------------------

    def _propose(
        self, kind: Literal["book", "reschedule", "cancel"], details: dict[str, str], readback: str,
        *, confirmed_requested: bool,
    ) -> dict[str, Any]:  # fmt: skip
        self.pending = Pending(kind, details)
        result: dict[str, Any] = {
            "status": "needs_confirmation",
            "readback": readback,
            "instruction": "Say the readback to the caller. Call again with confirmed=true "
            "only after they clearly agree.",
        }
        if confirmed_requested:
            result["note"] = (
                "Not committed: these details were not read back to the caller yet "
                "(or they changed). Read this back first."
            )
        return result

    def _matches(self, kind: str, details: dict[str, str]) -> bool:
        return self.pending is not None and (self.pending.kind, self.pending.details) == (
            kind,
            details,
        )

    def _date(self, value: str) -> date:
        try:
            day = date.fromisoformat(value.strip())
        except ValueError:
            parsed = parse_date(value, self.today)
            if parsed is None:
                raise ToolError("invalid_date", f"Unclear date: {value!r}") from None
            day = parsed
        if day < self.today:
            raise ToolError("past_date", f"{day.isoformat()} is in the past")
        if day > self.today + timedelta(days=self.horizon_days):
            raise ToolError("beyond_horizon", f"Bookings open only {self.horizon_days} days ahead")
        return day

    def _time(self, value: str) -> time:
        try:
            return time.fromisoformat(value.strip())
        except ValueError:
            parsed = parse_time(value)
            if parsed is None:
                raise ToolError("invalid_time", f"Unclear time: {value!r}") from None
            return parsed

    def _doctor(self, value: str | None, service_code: str | None) -> catalog.Doctor | None:
        if not value:
            return None
        doctor = catalog.resolve_doctor(value)
        if doctor is None:
            raise ToolError(
                "unknown_doctor", f"No doctor matches {value!r}",
                doctors=[d.id for d in catalog.DOCTORS],
            )  # fmt: skip
        if service_code and service_code not in doctor.services:
            raise ToolError(
                "doctor_does_not_provide_service",
                f"{doctor.id} does not provide {service_code}",
                doctors_for_service=[d.id for d in catalog.doctors_for(service_code)],
            )
        return doctor

    def _free(
        self, day: date, doctor: catalog.Doctor | None, service: catalog.Service | None,
        start: time | None, end: time | None,
    ) -> list[Slot]:  # fmt: skip
        slots = self.calendar.free_slots(
            day,
            doctor_id=doctor.id if doctor else None,
            service=service.code if service else None,
            start=start,
            end=end,
        )
        return [s for s in slots if s.start >= self.now + MIN_LEAD]

    def _alternatives(
        self, day: date, doctor: catalog.Doctor | None, service: catalog.Service | None,
        start: time | None, end: time | None,
    ) -> dict[str, Any]:  # fmt: skip
        alternatives: dict[str, Any] = {}
        if start or end:
            same_day = self._free(day, doctor, service, None, None)
            if same_day:
                alternatives["same_day_other_times"] = _group_times(same_day, limit=4)
        nearby = []
        for offset in range(1, 8):
            other = day + timedelta(days=offset)
            if other > self.today + timedelta(days=self.horizon_days):
                break
            slots = self._free(other, doctor, service, start, end)
            if slots:
                nearby.append({"date": other.isoformat(), "day": format_date(other),
                               "times": _group_times(slots, limit=3)})  # fmt: skip
            if len(nearby) == 3:
                break
        alternatives["next_days"] = nearby
        return alternatives

    def _check_bookable(self, start: datetime) -> None:
        if start.date().weekday() in catalog.CLOSED_WEEKDAYS:
            raise ToolError("clinic_closed", "The clinic is closed on Fridays")
        if start < self.now + MIN_LEAD:
            raise ToolError("too_soon", "That time has passed or is less than 30 minutes away")

    def _pick_doctor(
        self, start: datetime, service_code: str, requested: str | None, prefer: str | None = None
    ) -> catalog.Doctor:
        """The requested doctor, else `prefer`, else any doctor free for the service at `start`."""
        doctor = self._doctor(requested, service_code)
        candidates = [doctor] if doctor else list(catalog.doctors_for(service_code))
        if prefer and not doctor:
            candidates.sort(key=lambda d: d.id != prefer)
        for candidate in candidates:
            if self.calendar.is_free(candidate.id, start):
                return candidate
        slots = self._free(start.date(), doctor, catalog.get_service(service_code), None, None)
        raise ToolError(
            "slot_unavailable", "That time is not available",
            same_day_free_times=_group_times(slots, limit=6),
        )  # fmt: skip

    def _find(self, patient_name: str, ref: str | None, day: date | None) -> Appointment:
        name = _clean_name(patient_name)
        matches = self.calendar.find_appointments(
            patient_name=name, ref=ref.strip() if ref else None, day=day
        )
        if not matches:
            raise ToolError("appointment_not_found", "No active appointment matches those details")
        if len(matches) > 1:
            raise ToolError(
                "ambiguous", "Several appointments match; ask which one",
                candidates=[self._describe(m) for m in matches],
            )  # fmt: skip
        return matches[0]

    def _say(self, start: datetime) -> str:
        return f"{spoken_date(start.date(), self.today)} الساعة {spoken_time(start.time())}"

    def _describe(self, appt: Appointment) -> dict[str, str]:
        return {
            "booking_ref": appt.ref,
            "patient_name": appt.patient_name,
            "service": catalog.get_service(appt.service).name_ar,
            "doctor": catalog.get_doctor(appt.doctor_id).name_ar,
            "date": appt.start.date().isoformat(),
            "time": appt.start.strftime("%H:%M"),
            "spoken": self._say(appt.start),
        }


def _clean_name(name: str) -> str:
    cleaned = " ".join(name.split())
    if len(cleaned) < 2:
        raise ToolError("invalid_name", "Ask the caller for their name")
    return cleaned


def _group_times(slots: list[Slot], limit: int = MAX_TIMES) -> list[dict[str, Any]]:
    """Distinct start times with the doctors free at each: [{"time", "spoken", "doctors"}]."""
    grouped: dict[datetime, list[str]] = {}
    for slot in slots:
        grouped.setdefault(slot.start, []).append(slot.doctor_id)
    return [
        {"time": start.strftime("%H:%M"), "spoken": spoken_time(start.time()), "doctors": doctors}
        for start, doctors in list(grouped.items())[:limit]
    ]
