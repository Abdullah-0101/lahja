"""Per-turn escalation signals: explicit requests for a human, frustration, unclear audio."""

from __future__ import annotations

import re

from lahja.normalization.text import normalize_arabic

_HUMAN = re.compile(
    r"موظف|انسان|شخص حقيقي|احد من العياده|اكلم احد|ابي احد|خدمه العملاء|الاستقبال"
    r"|\b(?:human|real person|representative|operator|customer service|agent)\b"
)
_FRUSTRATION = re.compile(
    r"ما فهمت|مافهمت|ما تفهم|ماتفهم|ما فهمتني|زهقت|طفشت|ياخي|يا اخي|قلت لك|قلتلك|كم مره|"
    r"غلط غلط|ما ينفع|سيء|\b(?:useless|you don.?t understand|not what i said|annoying)\b"
)


class HandoffDetector:
    """Turns caller text and STT confidence into short signals for the [context] block."""

    def __init__(self, low_confidence: float = 0.55, streak_needed: int = 2) -> None:
        self._low = low_confidence
        self._needed = streak_needed
        self._streak = 0

    def observe(self, text: str, confidence: float | None) -> list[str]:
        norm = normalize_arabic(text)
        signals = []
        if _HUMAN.search(norm):
            signals.append("caller asked for a human; call handoff_to_human now")
        if _FRUSTRATION.search(norm):
            signals.append(
                "caller sounds frustrated; apologise in one short sentence and offer a colleague"
            )
        self._streak = self._streak + 1 if confidence is not None and confidence < self._low else 0
        if self._streak >= self._needed:
            signals.append(
                f"speech recognition was unclear {self._streak} turns in a row; "
                "if you still can't understand, hand off to a colleague"
            )
        return signals
