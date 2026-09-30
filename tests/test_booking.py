from __future__ import annotations

from datetime import date, time, timedelta

import pytest

from lahja.booking import BookingError, SqlCalendar, build_calendar
from lahja.booking.catalog import resolve_doctor, resolve_service
from lahja.booking.seed import at
from tests.conftest import TODAY

MONDAY = TODAY + timedelta(days=1)
FRIDAY = TODAY + timedelta(days=5)


def test_slots_follow_doctor_schedule_and_shifts(calendar: SqlCalendar) -> None:
    sara = calendar.free_slots(TODAY, doctor_id="dr_sara")
    starts = {s.start.time() for s in sara}
    assert time(9, 0) in starts and time(12, 30) in starts
    assert time(13, 0) not in starts and time(15, 30) not in starts
    assert time(16, 0) in starts and time(20, 30) in starts
    assert len(sara) == 18
    # Dr. Fahad does not work on Sundays; nobody works on Friday.
    assert calendar.free_slots(TODAY, doctor_id="dr_fahad") == []
    assert calendar.free_slots(FRIDAY) == []


def test_free_slots_filters_by_service_and_window(calendar: SqlCalendar) -> None:
    slots = calendar.free_slots(MONDAY, service="ortho_consult", start=time(16), end=time(18))
    assert {s.doctor_id for s in slots} == {"dr_fahad"}
    assert [s.start.time() for s in slots] == [time(16), time(16, 30), time(17), time(17, 30)]


def test_book_marks_slot_taken(calendar: SqlCalendar) -> None:
    appt = calendar.book(
        patient_name="محمد الغامدي",
        doctor_id="dr_sara",
        start=at(TODAY, "16:00"),
        service="cleaning",
    )
    assert appt.status == "booked" and len(appt.ref) == 4
    assert not calendar.is_free("dr_sara", at(TODAY, "16:00"))
    with pytest.raises(BookingError) as err:
        calendar.book(
            patient_name="شخص آخر", doctor_id="dr_sara", start=at(TODAY, "16:00"), service="checkup"
        )
    assert err.value.code == "slot_taken"


def test_book_rejects_closed_time_and_wrong_service(calendar: SqlCalendar) -> None:
    with pytest.raises(BookingError) as closed:
        calendar.book(
            patient_name="x", doctor_id="dr_sara", start=at(TODAY, "14:00"), service="cleaning"
        )
    assert closed.value.code == "no_such_slot"
    with pytest.raises(BookingError) as mismatch:
        calendar.book(
            patient_name="x", doctor_id="dr_fahad", start=at(MONDAY, "16:00"), service="cleaning"
        )
    assert mismatch.value.code == "service_mismatch"


def test_find_by_normalized_name_ref_and_day(calendar: SqlCalendar) -> None:
    appt = calendar.book(
        patient_name="عبد الله الشهراني",
        doctor_id="dr_sara",
        start=at(TODAY, "10:00"),
        service="checkup",
    )
    assert calendar.find_appointments(patient_name="عبدالله الشهراني") == [appt]
    assert calendar.find_appointments(patient_name="عبدالله") == [appt]
    assert calendar.find_appointments(ref=appt.ref) == [appt]
    assert calendar.find_appointments(patient_name="عبدالله", day=MONDAY) == []


def test_reschedule_moves_slot_and_keeps_ref(calendar: SqlCalendar) -> None:
    appt = calendar.book(
        patient_name="نوف", doctor_id="dr_sara", start=at(TODAY, "10:00"), service="checkup"
    )
    moved = calendar.reschedule(
        appt.ref, doctor_id="dr_khalid", start=at(MONDAY + timedelta(days=1), "17:00")
    )
    assert moved.ref == appt.ref and moved.doctor_id == "dr_khalid"
    assert calendar.is_free("dr_sara", at(TODAY, "10:00"))
    assert not calendar.is_free("dr_khalid", at(MONDAY + timedelta(days=1), "17:00"))


def test_cancel_frees_slot_and_hides_appointment(calendar: SqlCalendar) -> None:
    appt = calendar.book(
        patient_name="نوف", doctor_id="dr_sara", start=at(TODAY, "10:00"), service="checkup"
    )
    cancelled = calendar.cancel(appt.ref)
    assert cancelled.status == "cancelled"
    assert calendar.is_free("dr_sara", at(TODAY, "10:00"))
    assert calendar.find_appointments(patient_name="نوف") == []
    with pytest.raises(BookingError):
        calendar.cancel(appt.ref)


def test_seeded_calendar_is_deterministic() -> None:
    def booked_count(seed: int) -> list[str]:
        cal = build_calendar(
            "sqlite://", first_day=TODAY, horizon_days=3, fill_ratio=0.3, seed=seed
        )
        return [a.start.isoformat() + a.doctor_id for a in cal.find_appointments()]

    assert booked_count(1) == booked_count(1)
    assert booked_count(1) != booked_count(2)


def test_catalog_resolution() -> None:
    assert resolve_doctor("دكتورة سارة").id == "dr_sara"  # type: ignore[union-attr]
    assert resolve_doctor("Dr. Fahad").id == "dr_fahad"  # type: ignore[union-attr]
    assert resolve_doctor("الدكتور الزهراني").id == "dr_khalid"  # type: ignore[union-attr]
    assert resolve_doctor("دكتور مجهول") is None
    assert resolve_service("cleaning").code == "cleaning"  # type: ignore[union-attr]
    assert resolve_service("تنظيف").code == "cleaning"  # type: ignore[union-attr]
    assert resolve_service("braces").code == "ortho_consult"  # type: ignore[union-attr]


def test_file_database_persists(tmp_path: object) -> None:
    url = f"sqlite:///{tmp_path}/db/lahja.db"
    first = build_calendar(url, first_day=date(2026, 10, 4), horizon_days=2)
    first.book(patient_name="ريم", doctor_id="dr_sara", start=at(TODAY, "09:00"), service="checkup")
    second = build_calendar(url, first_day=date(2026, 10, 4), horizon_days=2)
    assert len(second.find_appointments(patient_name="ريم")) == 1
