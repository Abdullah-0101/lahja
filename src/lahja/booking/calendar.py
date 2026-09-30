"""Calendar backend interface and its SQLite implementation."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from lahja.booking import catalog
from lahja.booking.models import AppointmentRow, DoctorRow, SlotRow
from lahja.normalization.text import normalize_name


class BookingError(Exception):
    """A booking operation could not be completed; `code` is machine-readable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Slot:
    doctor_id: str
    start: datetime


@dataclass(frozen=True)
class Appointment:
    ref: str
    patient_name: str
    phone: str | None
    doctor_id: str
    service: str
    start: datetime
    status: str


class CalendarBackend(Protocol):
    """Everything the tools need from a calendar. Swap for Google Calendar later."""

    def free_slots(
        self,
        day: date,
        *,
        doctor_id: str | None = None,
        service: str | None = None,
        start: time | None = None,
        end: time | None = None,
    ) -> list[Slot]: ...

    def is_free(self, doctor_id: str, start: datetime) -> bool: ...

    def book(
        self,
        *,
        patient_name: str,
        doctor_id: str,
        start: datetime,
        service: str,
        phone: str | None = None,
        ref: str | None = None,
    ) -> Appointment: ...

    def find_appointments(
        self, *, patient_name: str | None = None, ref: str | None = None, day: date | None = None
    ) -> list[Appointment]: ...

    def reschedule(self, ref: str, *, doctor_id: str, start: datetime) -> Appointment: ...

    def cancel(self, ref: str) -> Appointment: ...


class SqlCalendar:
    """`CalendarBackend` on SQLAlchemy. Slots are materialized per doctor and day."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sessions = session_factory

    # --- setup -----------------------------------------------------------------

    def ensure_catalog(self) -> None:
        with self._sessions.begin() as s:
            existing = set(s.scalars(select(DoctorRow.id)))
            for d in catalog.DOCTORS:
                if d.id not in existing:
                    s.add(
                        DoctorRow(
                            id=d.id,
                            name_ar=d.name_ar,
                            name_en=d.name_en,
                            specialty_ar=d.specialty_ar,
                            specialty_en=d.specialty_en,
                        )
                    )

    def ensure_slots(self, first_day: date, days: int) -> None:
        """Create any missing slots for `days` days starting at `first_day`."""
        with self._sessions.begin() as s:
            last = datetime.combine(first_day + timedelta(days=days), time.min)
            rows = s.execute(
                select(SlotRow.doctor_id, SlotRow.start).where(
                    SlotRow.start >= datetime.combine(first_day, time.min),
                    SlotRow.start < last,
                )
            )
            existing = {(doctor_id, start) for doctor_id, start in rows}
            for offset in range(days):
                day = first_day + timedelta(days=offset)
                for doctor in catalog.DOCTORS:
                    for start in _working_starts(doctor, day):
                        if (doctor.id, start) not in existing:
                            s.add(SlotRow(doctor_id=doctor.id, start=start))

    # --- queries ---------------------------------------------------------------

    def free_slots(
        self,
        day: date,
        *,
        doctor_id: str | None = None,
        service: str | None = None,
        start: time | None = None,
        end: time | None = None,
    ) -> list[Slot]:
        doctor_ids = [d.id for d in catalog.doctors_for(service)]
        if doctor_id is not None:
            doctor_ids = [i for i in doctor_ids if i == doctor_id]
        lo = datetime.combine(day, start or time.min)
        hi = (
            datetime.combine(day, end)
            if end
            else datetime.combine(day + timedelta(days=1), time.min)
        )
        with self._sessions() as s:
            rows = s.scalars(
                select(SlotRow)
                .where(
                    SlotRow.doctor_id.in_(doctor_ids),
                    SlotRow.start >= lo,
                    SlotRow.start < hi,
                    SlotRow.is_booked.is_(False),
                )
                .order_by(SlotRow.start, SlotRow.doctor_id)
            )
            return [Slot(r.doctor_id, r.start) for r in rows]

    def is_free(self, doctor_id: str, start: datetime) -> bool:
        with self._sessions() as s:
            slot = _slot_at(s, doctor_id, start)
            return slot is not None and not slot.is_booked

    def find_appointments(
        self, *, patient_name: str | None = None, ref: str | None = None, day: date | None = None
    ) -> list[Appointment]:
        """Active appointments matching all given filters (name match is fuzzy-normalized)."""
        with self._sessions() as s:
            query = select(AppointmentRow).join(SlotRow).where(AppointmentRow.status == "booked")
            if ref:
                query = query.where(AppointmentRow.ref == ref.strip())
            if day:
                query = query.where(
                    SlotRow.start >= datetime.combine(day, time.min),
                    SlotRow.start < datetime.combine(day + timedelta(days=1), time.min),
                )
            rows = list(s.scalars(query.order_by(SlotRow.start)))
            if patient_name:
                key = normalize_name(patient_name)
                rows = [r for r in rows if _names_match(key, r.patient_key)]
            return [_to_appointment(r) for r in rows]

    def all_appointments(self) -> list[Appointment]:
        """Every appointment, cancelled ones included (for audits and evals)."""
        with self._sessions() as s:
            return [_to_appointment(r) for r in s.scalars(select(AppointmentRow))]

    # --- commands --------------------------------------------------------------

    def book(
        self,
        *,
        patient_name: str,
        doctor_id: str,
        start: datetime,
        service: str,
        phone: str | None = None,
        ref: str | None = None,
    ) -> Appointment:
        if service not in catalog.get_doctor(doctor_id).services:
            raise BookingError("service_mismatch", f"{doctor_id} does not provide {service}")
        with self._sessions.begin() as s:
            slot = _slot_at(s, doctor_id, start)
            if slot is None:
                raise BookingError("no_such_slot", "The clinic is closed at that time")
            if slot.is_booked:
                raise BookingError("slot_taken", "That slot is already booked")
            slot.is_booked = True
            now = datetime.now()
            row = AppointmentRow(
                ref=ref or _new_ref(s),
                patient_name=patient_name.strip(),
                patient_key=normalize_name(patient_name),
                phone=phone,
                service=service,
                slot=slot,
                created_at=now,
                updated_at=now,
            )
            s.add(row)
            s.flush()
            return _to_appointment(row)

    def reschedule(self, ref: str, *, doctor_id: str, start: datetime) -> Appointment:
        with self._sessions.begin() as s:
            row = _active_by_ref(s, ref)
            if row.service not in catalog.get_doctor(doctor_id).services:
                raise BookingError(
                    "service_mismatch", f"{doctor_id} does not provide {row.service}"
                )
            new_slot = _slot_at(s, doctor_id, start)
            if new_slot is None:
                raise BookingError("no_such_slot", "The clinic is closed at that time")
            if new_slot.is_booked:
                raise BookingError("slot_taken", "That slot is already booked")
            row.slot.is_booked = False
            new_slot.is_booked = True
            row.slot = new_slot
            row.updated_at = datetime.now()
            s.flush()
            return _to_appointment(row)

    def cancel(self, ref: str) -> Appointment:
        with self._sessions.begin() as s:
            row = _active_by_ref(s, ref)
            row.status = "cancelled"
            row.slot.is_booked = False
            row.updated_at = datetime.now()
            s.flush()
            return _to_appointment(row)


def _working_starts(doctor: catalog.Doctor, day: date) -> list[datetime]:
    if day.weekday() in catalog.CLOSED_WEEKDAYS or day.weekday() not in doctor.weekdays:
        return []
    starts = []
    step = timedelta(minutes=catalog.SLOT_MINUTES)
    for open_at, close_at in catalog.SHIFTS:
        cursor = datetime.combine(day, open_at)
        while cursor + step <= datetime.combine(day, close_at):
            starts.append(cursor)
            cursor += step
    return starts


def _slot_at(s: Session, doctor_id: str, start: datetime) -> SlotRow | None:
    return s.scalar(select(SlotRow).where(SlotRow.doctor_id == doctor_id, SlotRow.start == start))


def _active_by_ref(s: Session, ref: str) -> AppointmentRow:
    row = s.scalar(
        select(AppointmentRow).where(
            AppointmentRow.ref == ref.strip(), AppointmentRow.status == "booked"
        )
    )
    if row is None:
        raise BookingError("not_found", f"No active appointment with ref {ref}")
    return row


def _new_ref(s: Session) -> str:
    while True:
        ref = f"{secrets.randbelow(9000) + 1000}"
        if s.scalar(select(AppointmentRow.id).where(AppointmentRow.ref == ref)) is None:
            return ref


def _names_match(query_key: str, stored_key: str) -> bool:
    """Full-name equality, or every query token present (e.g. first name only)."""
    if query_key == stored_key:
        return True
    stored = stored_key.split()
    return all(token in stored for token in query_key.split())


def _to_appointment(row: AppointmentRow) -> Appointment:
    return Appointment(
        ref=row.ref,
        patient_name=row.patient_name,
        phone=row.phone,
        doctor_id=row.slot.doctor_id,
        service=row.service,
        start=row.slot.start,
        status=row.status,
    )
