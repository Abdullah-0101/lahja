"""Synthetic clinic FAQ answers, written in Saudi Arabic for direct use in replies."""

from __future__ import annotations

from typing import Literal

from lahja.booking.catalog import CLINIC_NAME_AR, DOCTORS, SERVICES

InfoTopic = Literal[
    "hours",
    "location",
    "services",
    "prices",
    "insurance",
    "payment",
    "parking",
    "cancellation_policy",
    "doctors",
    "first_visit",
]

_PRICES_SAR = {
    "checkup": "150",
    "cleaning": "250 إلى 350",
    "filling": "300 إلى 600",
    "extraction": "250 إلى 800",
    "whitening": "1200",
    "root_canal": "900 إلى 1800",
    "ortho_consult": "مجانية",
    "pediatric": "150",
}

_WEEKDAY_AR = {0: "الاثنين", 1: "الثلاثاء", 2: "الأربعاء", 3: "الخميس", 5: "السبت", 6: "الأحد"}


def _doctors() -> str:
    lines = []
    for d in DOCTORS:
        days = "، ".join(_WEEKDAY_AR[w] for w in (6, 0, 1, 2, 3, 5) if w in d.weekdays)
        lines.append(f"{d.name_ar} ({d.specialty_ar}) — تداوم: {days}")
    return "\n".join(lines)


def _prices() -> str:
    lines = [f"{s.name_ar}: {_PRICES_SAR[s.code]} ريال" for s in SERVICES]
    return "الأسعار تقريبية وتتحدد بعد الكشف:\n" + "\n".join(lines)


CLINIC_INFO: dict[str, str] = {
    "hours": (
        "نداوم من السبت إلى الخميس، فترتين: الصباحية من تسع الصبح إلى وحدة الظهر، "
        "والمسائية من أربع العصر إلى تسع بالليل. الجمعة إجازة."
    ),
    "location": (
        f"{CLINIC_NAME_AR} في حي النرجس شمال الرياض، على طريق أنس بن مالك، "
        "مقابل الحديقة. نرسل لك اللوكيشن برسالة بعد الحجز."
    ),
    "services": "نقدم: " + "، ".join(s.name_ar for s in SERVICES) + ".",
    "prices": _prices(),
    "insurance": (
        "نقبل أغلب شركات التأمين الكبيرة مثل بوبا والتعاونية وميدغلف. "
        "التغطية تعتمد على بوليصتك، والموافقة المسبقة يتابعها قسم التأمين."
    ),
    "payment": "نقبل مدى، وفيزا، وماستركارد، وأبل باي، والتقسيط عن طريق تابي.",
    "parking": "فيه مواقف مجانية قدام العيادة ومواقف مظللة في القبو.",
    "cancellation_policy": (
        "تقدر تلغي أو تغير موعدك مجانًا قبل الموعد بأربع وعشرين ساعة. "
        "لو تأخرت أكثر من ربع ساعة ممكن ينتقل موعدك لوقت ثاني."
    ),
    "doctors": _doctors(),
    "first_visit": (
        "في أول زيارة احضر قبل موعدك بعشر دقايق مع الهوية وبطاقة التأمين لو عندك، "
        "وبيسوي لك الدكتور كشف وأشعة لو احتاج."
    ),
}
