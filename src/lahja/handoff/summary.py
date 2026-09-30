"""Structured handoff summary for a human agent."""

from __future__ import annotations

import secrets
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

HandoffReason = Literal[
    "user_request", "frustration", "low_confidence", "emergency", "out_of_scope", "other"
]
Intent = Literal["book", "reschedule", "cancel", "question", "emergency", "complaint", "other"]


class HandoffSummary(BaseModel):
    """Everything a human needs to continue the call without asking again."""

    id: str = Field(default_factory=lambda: f"H-{secrets.token_hex(3).upper()}")
    reason: HandoffReason
    priority: Literal["urgent", "normal"]
    intent: Intent
    summary: str
    patient_name: str | None = None
    pending_request: dict[str, str] | None = None
    signals: list[str] = Field(default_factory=list)
    recent_caller_turns: list[str] = Field(default_factory=list)
    created_at: datetime


def caller_message(reason: HandoffReason) -> str:
    """What the agent tells the caller once the handoff is created."""
    if reason == "emergency":
        return (
            "سلامتك. إذا عندك نزيف ما وقف أو تورم يأثر على التنفس أو البلع، "
            "اتصل على الهلال الأحمر ٩٩٧ أو روح لأقرب طوارئ الحين. "
            "وبلغت زميلنا يتواصل معك على طول."
        )
    return "أبشر، حوّلت طلبك لأحد الزملاء، وبيتواصل معك خلال دقايق ومعه كل التفاصيل."
