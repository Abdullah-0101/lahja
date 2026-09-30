"""Synthetic clinic catalog: services, doctors, and opening hours.

All names and data here are fictional.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time

from lahja.normalization.text import normalize_arabic

CLINIC_NAME_AR = "عيادات ابتسامة الرياض"
CLINIC_NAME_EN = "Riyadh Smile Dental Clinics"

SLOT_MINUTES = 30
# Split shift, common in Saudi clinics. Friday (weekday 4) is closed.
SHIFTS: tuple[tuple[time, time], ...] = ((time(9, 0), time(13, 0)), (time(16, 0), time(21, 0)))
CLOSED_WEEKDAYS: frozenset[int] = frozenset({4})


@dataclass(frozen=True)
class Service:
    code: str
    name_ar: str
    name_en: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Doctor:
    id: str
    name_ar: str
    name_en: str
    spoken_ar: str  # how the agent says it: "الدكتورة سارة القحطاني"
    specialty_ar: str
    specialty_en: str
    services: tuple[str, ...]
    weekdays: frozenset[int]  # Python weekday numbers (Mon=0 ... Sun=6)


SERVICES: tuple[Service, ...] = (
    Service("checkup", "كشف وفحص", "Check-up", ("كشف", "فحص", "مراجعه", "checkup", "check up")),
    Service("cleaning", "تنظيف أسنان", "Cleaning", ("تنظيف", "تلميع", "cleaning")),
    Service("filling", "حشوة", "Filling", ("حشوه", "حشو", "تسوس", "filling")),
    Service("extraction", "خلع", "Extraction", ("خلع", "قلع", "extraction")),
    Service("whitening", "تبييض", "Whitening", ("تبييض", "تبيض", "whitening")),
    Service("root_canal", "علاج عصب", "Root canal", ("عصب", "سحب عصب", "root canal")),
    Service(
        "ortho_consult",
        "استشارة تقويم",
        "Orthodontic consultation",
        ("تقويم", "braces", "orthodontic"),
    ),
    Service("pediatric", "أسنان أطفال", "Pediatric dentistry", ("اطفال", "طفل", "ولدي", "بنتي")),
)

DOCTORS: tuple[Doctor, ...] = (
    Doctor(
        "dr_sara",
        "د. سارة القحطاني",
        "Dr. Sara Alqahtani",
        "الدكتورة سارة القحطاني",
        "طب أسنان عام",
        "General dentistry",
        ("checkup", "cleaning", "filling", "extraction", "whitening"),
        frozenset({6, 0, 1, 2, 3}),  # Sun-Thu
    ),
    Doctor(
        "dr_khalid",
        "د. خالد الزهراني",
        "Dr. Khalid Alzahrani",
        "الدكتور خالد الزهراني",
        "علاج العصب",
        "Endodontics",
        ("root_canal", "filling", "checkup"),
        frozenset({5, 6, 1, 3}),  # Sat, Sun, Tue, Thu
    ),
    Doctor(
        "dr_fahad",
        "د. فهد العتيبي",
        "Dr. Fahad Alotaibi",
        "الدكتور فهد العتيبي",
        "تقويم الأسنان",
        "Orthodontics",
        ("ortho_consult",),
        frozenset({5, 0, 2}),  # Sat, Mon, Wed
    ),
    Doctor(
        "dr_noura",
        "د. نورة الشهري",
        "Dr. Noura Alshehri",
        "الدكتورة نورة الشهري",
        "أسنان الأطفال",
        "Pediatric dentistry",
        ("pediatric", "cleaning"),
        frozenset({6, 0, 1, 2}),  # Sun-Wed
    ),
)

_SERVICES_BY_CODE = {s.code: s for s in SERVICES}
_DOCTORS_BY_ID = {d.id: d for d in DOCTORS}


def get_service(code: str) -> Service:
    return _SERVICES_BY_CODE[code]


def get_doctor(doctor_id: str) -> Doctor:
    return _DOCTORS_BY_ID[doctor_id]


def resolve_service(value: str | None) -> Service | None:
    """Match a service code, Arabic/English name, or alias."""
    if not value:
        return None
    if value in _SERVICES_BY_CODE:
        return _SERVICES_BY_CODE[value]
    key = normalize_arabic(value)
    for service in SERVICES:
        names = (service.name_ar, service.name_en, *service.aliases)
        if any(normalize_arabic(n) in key or key in normalize_arabic(n) for n in names):
            return service
    return None


def resolve_doctor(value: str | None) -> Doctor | None:
    """Match a doctor id or a (partial) Arabic/English name such as "دكتورة سارة"."""
    if not value:
        return None
    if value in _DOCTORS_BY_ID:
        return _DOCTORS_BY_ID[value]
    key = normalize_arabic(value)
    for doctor in DOCTORS:
        tokens = normalize_arabic(f"{doctor.name_ar} {doctor.name_en}").split()
        tokens = [t for t in tokens if t not in {"د", "dr"} and len(t) > 2]
        if any(t in key.split() or t == key for t in tokens):
            return doctor
    return None


def doctors_for(service_code: str | None) -> tuple[Doctor, ...]:
    if service_code is None:
        return DOCTORS
    return tuple(d for d in DOCTORS if service_code in d.services)
