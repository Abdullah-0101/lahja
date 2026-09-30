from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

import pytest

from lahja.booking import SqlCalendar
from lahja.booking.seed import at
from lahja.llm.base import ToolCall
from lahja.tools.executor import ToolExecutor
from lahja.tools.schemas import TOOL_SPECS
from tests.conftest import TODAY

NOW = datetime.combine(TODAY, datetime.min.time()).replace(hour=10)  # Sunday 10:00
MONDAY = (TODAY + timedelta(days=1)).isoformat()


@pytest.fixture
def tools(calendar: SqlCalendar) -> ToolExecutor:
    return ToolExecutor(calendar, now=NOW, horizon_days=14)


def run(tools: ToolExecutor, name: str, **args: Any) -> tuple[dict[str, Any], bool]:
    result = tools.execute(ToolCall("t1", name, args))
    return json.loads(result.content), result.is_error


def test_tool_specs_are_clean_json_schema() -> None:
    names = [spec.name for spec in TOOL_SPECS]
    assert names == [
        "check_availability",
        "book_appointment",
        "reschedule_appointment",
        "cancel_appointment",
        "get_clinic_info",
        "handoff_to_human",
    ]
    book = next(s for s in TOOL_SPECS if s.name == "book_appointment").input_schema
    assert book["additionalProperties"] is False
    assert set(book["required"]) == {"patient_name", "date", "time", "service", "confirmed"}
    assert book["properties"]["doctor"] == {
        "type": "string",
        "description": "Doctor id, if the caller chose one.",
    }
    assert "title" not in json.dumps(book)


def test_check_availability_filters_past_and_window(tools: ToolExecutor) -> None:
    result, err = run(tools, "check_availability", date=TODAY.isoformat(), service="cleaning")
    assert not err
    times = [t["time"] for t in result["times"]]
    assert times[0] == "10:30"  # nothing earlier than now + 30 minutes
    evening, _ = run(tools, "check_availability", date=MONDAY, time_from="16:00", time_to="17:00")
    assert [t["time"] for t in evening["times"]] == ["16:00", "16:30"]
    assert evening["times"][0]["spoken"] == "أربع العصر"


def test_check_availability_closed_day_offers_alternatives(tools: ToolExecutor) -> None:
    friday = (TODAY + timedelta(days=5)).isoformat()
    result, err = run(tools, "check_availability", date=friday, service="checkup")
    assert not err and result["closed"] and result["times"] == []
    assert result["alternatives"]["next_days"][0]["date"] == (TODAY + timedelta(days=6)).isoformat()


def test_check_availability_accepts_arabic_expressions(tools: ToolExecutor) -> None:
    result, err = run(tools, "check_availability", date="بكرة", time_from="أربع العصر")
    assert not err and result["date"] == MONDAY and result["times"][0]["time"] == "16:00"


def test_two_phase_booking(tools: ToolExecutor, calendar: SqlCalendar) -> None:
    args = {"patient_name": "محمد الغامدي", "date": MONDAY, "time": "16:30", "service": "cleaning"}
    proposal, err = run(tools, "book_appointment", **args, confirmed=False)
    assert not err and proposal["status"] == "needs_confirmation"
    assert proposal["readback"] == (
        "بحجز لك تنظيف أسنان عند الدكتورة سارة القحطاني بكرة، الاثنين خمسة أكتوبر "
        "الساعة أربع ونص العصر، باسم محمد الغامدي. أأكد الحجز؟"
    )
    assert calendar.find_appointments() == []
    booked, err = run(tools, "book_appointment", **args, confirmed=True)
    assert not err and booked["status"] == "booked" and len(booked["booking_ref"]) == 4
    (appt,) = calendar.find_appointments(patient_name="محمد الغامدي")
    assert appt.start == at(TODAY + timedelta(days=1), "16:30") and appt.doctor_id == "dr_sara"


def test_confirming_without_readback_is_refused(tools: ToolExecutor, calendar: SqlCalendar) -> None:
    args = {"patient_name": "سارة", "date": MONDAY, "time": "16:30", "service": "cleaning"}
    result, _ = run(tools, "book_appointment", **args, confirmed=True)
    assert result["status"] == "needs_confirmation" and "note" in result
    assert calendar.find_appointments() == []


def test_changed_details_require_a_new_readback(tools: ToolExecutor, calendar: SqlCalendar) -> None:
    base = {"patient_name": "سارة العتيبي", "time": "16:30", "service": "cleaning"}
    run(tools, "book_appointment", **base, date=MONDAY, confirmed=False)
    tuesday = (TODAY + timedelta(days=2)).isoformat()
    result, _ = run(tools, "book_appointment", **base, date=tuesday, confirmed=True)
    assert result["status"] == "needs_confirmation"
    assert "الثلاثاء" in result["readback"]
    booked, _ = run(tools, "book_appointment", **base, date=tuesday, confirmed=True)
    assert booked["status"] == "booked"


def test_booking_taken_slot_suggests_free_times(tools: ToolExecutor, calendar: SqlCalendar) -> None:
    for doctor in ("dr_sara", "dr_noura"):
        calendar.book(
            patient_name="x",
            doctor_id=doctor,
            start=at(TODAY + timedelta(days=1), "16:00"),
            service="cleaning",
        )
    result, err = run(
        tools,
        "book_appointment",
        patient_name="ريم",
        date=MONDAY,
        time="16:00",
        service="cleaning",
        confirmed=False,
    )
    assert err and result["error"] == "slot_unavailable"
    assert result["same_day_free_times"][0]["time"] == "09:00"


def test_booking_validation_errors(tools: ToolExecutor) -> None:
    base = {"patient_name": "ريم", "service": "cleaning", "confirmed": False}
    friday = (TODAY + timedelta(days=5)).isoformat()
    assert (
        run(tools, "book_appointment", **base, date=friday, time="10:00")[0]["error"]
        == "clinic_closed"
    )
    assert (
        run(tools, "book_appointment", **base, date="2026-10-01", time="10:00")[0]["error"]
        == "past_date"
    )
    assert (
        run(tools, "book_appointment", **base, date="2026-12-01", time="10:00")[0]["error"]
        == "beyond_horizon"
    )
    assert (
        run(tools, "book_appointment", **base, date="مدري", time="10:00")[0]["error"]
        == "invalid_date"
    )
    wrong = run(tools, "book_appointment", **base, date=MONDAY, time="16:00", doctor="dr_fahad")[0]
    assert wrong["error"] == "doctor_does_not_provide_service"
    assert run(tools, "book_appointment", date=MONDAY)[0]["error"] == "invalid_arguments"
    assert run(tools, "delete_everything")[0]["error"] == "unknown_tool"


def test_reschedule_two_phase(tools: ToolExecutor, calendar: SqlCalendar) -> None:
    appt = calendar.book(
        patient_name="فهد السبيعي",
        doctor_id="dr_sara",
        start=at(TODAY + timedelta(days=1), "10:00"),
        service="checkup",
    )
    args = {"patient_name": "فهد السبيعي", "new_date": "بعد بكرة", "new_time": "17:00"}
    proposal, err = run(tools, "reschedule_appointment", **args, confirmed=False)
    assert not err and "من بكرة، الاثنين خمسة أكتوبر الساعة عشر الصبح" in proposal["readback"]
    done, _ = run(tools, "reschedule_appointment", **args, confirmed=True)
    assert done["status"] == "rescheduled" and done["booking_ref"] == appt.ref
    (moved,) = calendar.find_appointments(patient_name="فهد")
    assert moved.start == at(TODAY + timedelta(days=2), "17:00") and moved.doctor_id == "dr_sara"


def test_cancel_two_phase_and_lookup_errors(tools: ToolExecutor, calendar: SqlCalendar) -> None:
    first = calendar.book(
        patient_name="نوف الحربي",
        doctor_id="dr_sara",
        start=at(TODAY + timedelta(days=1), "10:00"),
        service="checkup",
    )
    calendar.book(
        patient_name="نوف الحربي",
        doctor_id="dr_sara",
        start=at(TODAY + timedelta(days=2), "10:00"),
        service="cleaning",
    )
    ambiguous, err = run(tools, "cancel_appointment", patient_name="نوف الحربي", confirmed=False)
    assert err and ambiguous["error"] == "ambiguous" and len(ambiguous["candidates"]) == 2
    missing, _ = run(tools, "cancel_appointment", patient_name="شخص غير موجود", confirmed=False)
    assert missing["error"] == "appointment_not_found"
    wrong_name, _ = run(
        tools, "cancel_appointment", patient_name="أحد ثاني", booking_ref=first.ref, confirmed=False
    )
    assert wrong_name["error"] == "appointment_not_found"
    args = {"patient_name": "نوف الحربي", "date": MONDAY}
    proposal, _ = run(tools, "cancel_appointment", **args, confirmed=False)
    assert proposal["readback"].startswith("بلغي موعد كشف وفحص بكرة")
    done, _ = run(tools, "cancel_appointment", **args, confirmed=True)
    assert done["status"] == "cancelled"
    assert [a.ref for a in calendar.find_appointments(patient_name="نوف")] != [first.ref]


def test_clinic_info_and_handoff(tools: ToolExecutor) -> None:
    info, err = run(tools, "get_clinic_info", topic="hours")
    assert not err and "الجمعة إجازة" in info["answer"]
    tools.caller_turns += ["أبي أحجز", "أبي أكلم موظف"]
    tools.signals.append("caller asked for a human")
    run(
        tools,
        "book_appointment",
        patient_name="ريم",
        date=MONDAY,
        time="16:00",
        service="cleaning",
        confirmed=False,
    )
    result, err = run(
        tools,
        "handoff_to_human",
        reason="user_request",
        intent="book",
        summary="تبي تحجز تنظيف بكرة أربع العصر وطلبت موظف.",
        patient_name="ريم",
    )
    assert not err and result["status"] == "handed_off"
    summary = tools.handoff
    assert summary is not None and summary.priority == "normal"
    assert summary.pending_request == {
        "action": "book",
        "patient": "ريم",
        "start": "2026-10-05T16:00:00",
        "service": "cleaning",
        "doctor": "dr_sara",
    }
    assert summary.recent_caller_turns == ["أبي أحجز", "أبي أكلم موظف"]
    assert summary.signals == ["caller asked for a human"]
