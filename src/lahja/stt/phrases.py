"""Recognition hints: clinic vocabulary, Saudi dialect words, and common English terms."""

from __future__ import annotations

from lahja.booking import catalog

_DIALECT = (
    "بكرة", "بعد بكرة", "الثلوث", "الربوع", "أبي", "أبغى", "ودي", "الحين", "إيه", "لا والله",
    "أبشر", "زين", "مو", "ونص", "العصر", "المغرب", "الأسبوع الجاي", "موعد", "رقم الحجز",
)  # fmt: skip
_ENGLISH = (
    "appointment", "booking", "cancel", "reschedule", "doctor", "cleaning", "check up",
    "whitening", "braces", "root canal", "filling", "insurance", "okay", "Bupa", "Tawuniya",
)  # fmt: skip


def recognition_phrases() -> list[str]:
    names = [part for d in catalog.DOCTORS for part in d.name_ar.split() if part != "د."]
    services = [s.name_ar for s in catalog.SERVICES]
    return list(dict.fromkeys([*names, *services, *_DIALECT, *_ENGLISH]))
