"""Deterministic synthetic data: calendar setup and pre-existing bookings."""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta

from lahja.booking import catalog
from lahja.booking.calendar import SqlCalendar
from lahja.booking.db import make_engine, make_session_factory

# Fictional patients used to make the calendar look realistically busy.
SYNTHETIC_PATIENTS: tuple[str, ...] = (
    "ريم العنزي",
    "تركي المطيري",
    "هيفاء السبيعي",
    "ماجد الحربي",
    "لمى الدوسري",
    "بندر الشمري",
    "جود العمري",
    "سلطان القرني",
    "أروى البقمي",
    "نايف الرشيدي",
)


def build_calendar(
    database_url: str, *, first_day: date, horizon_days: int, fill_ratio: float = 0.0, seed: int = 7
) -> SqlCalendar:
    """Create (or open) a calendar, ensure slots exist, and optionally pre-book some."""
    calendar = SqlCalendar(make_session_factory(make_engine(database_url)))
    calendar.ensure_catalog()
    calendar.ensure_slots(first_day, horizon_days)
    if fill_ratio > 0 and not calendar.find_appointments():
        seed_bookings(calendar, first_day, horizon_days, fill_ratio, random.Random(seed))
    return calendar


def seed_bookings(
    calendar: SqlCalendar, first_day: date, days: int, fill_ratio: float, rng: random.Random
) -> None:
    """Book roughly `fill_ratio` of all slots with synthetic patients."""
    for offset in range(days):
        day = first_day + timedelta(days=offset)
        for slot in calendar.free_slots(day):
            if rng.random() < fill_ratio:
                doctor = catalog.get_doctor(slot.doctor_id)
                calendar.book(
                    patient_name=rng.choice(SYNTHETIC_PATIENTS),
                    doctor_id=slot.doctor_id,
                    start=slot.start,
                    service=rng.choice(doctor.services),
                )


def at(day: date, hhmm: str) -> datetime:
    """`at(date(2026, 10, 4), "16:30")` -> datetime; handy for tests and eval setup."""
    hour, minute = hhmm.split(":")
    return datetime.combine(day, time(int(hour), int(minute)))
