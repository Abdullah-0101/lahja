"""SQLAlchemy ORM models. Datetimes are naive clinic-local time."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class DoctorRow(Base):
    __tablename__ = "doctors"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name_ar: Mapped[str] = mapped_column(String(80))
    name_en: Mapped[str] = mapped_column(String(80))
    specialty_ar: Mapped[str] = mapped_column(String(80))
    specialty_en: Mapped[str] = mapped_column(String(80))


class SlotRow(Base):
    __tablename__ = "slots"
    __table_args__ = (UniqueConstraint("doctor_id", "start"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    doctor_id: Mapped[str] = mapped_column(ForeignKey("doctors.id"), index=True)
    start: Mapped[datetime] = mapped_column(index=True)
    is_booked: Mapped[bool] = mapped_column(default=False)


class AppointmentRow(Base):
    __tablename__ = "appointments"

    id: Mapped[int] = mapped_column(primary_key=True)
    ref: Mapped[str] = mapped_column(String(8), unique=True)
    patient_name: Mapped[str] = mapped_column(String(120))
    patient_key: Mapped[str] = mapped_column(String(120), index=True)
    phone: Mapped[str | None] = mapped_column(String(20))
    service: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="booked")
    slot_id: Mapped[int] = mapped_column(ForeignKey("slots.id"))
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]

    slot: Mapped[SlotRow] = relationship()
