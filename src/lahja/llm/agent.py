"""The dialog agent: conversation history, context hints, and the tool-calling loop."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from lahja.booking.catalog import CLOSED_WEEKDAYS
from lahja.handoff.detector import HandoffDetector
from lahja.handoff.safety import detect_emergency
from lahja.handoff.summary import HandoffSummary, caller_message
from lahja.llm.base import (
    AssistantMessage,
    LLMClient,
    LLMError,
    LLMResponse,
    Message,
    TextDelta,
    ToolCall,
    ToolCallStarted,
    ToolResultsMessage,
    UserMessage,
)
from lahja.llm.prompts import STATIC_SYSTEM_PROMPT, session_prompt
from lahja.normalization.annotate import annotate
from lahja.tools.executor import ToolExecutor
from lahja.tools.schemas import TOOL_SPECS

log = logging.getLogger(__name__)

MAX_STEPS = 6
ERROR_TEXT = "المعذرة، صار عندي خلل بسيط. ممكن تعيد طلبك؟"
REFUSAL_TEXT = "المعذرة، ما أقدر أساعد في هذا الطلب. أقدر أخدمك بحجز أو معلومة عن العيادة؟"
_EMERGENCY_AR = {
    "severe_bleeding": "نزيف ما يوقف",
    "airway": "تورم أو صعوبة في التنفس أو البلع",
    "trauma": "إصابة في الوجه أو الفك",
    "explicit": "المتصل ذكر أنها حالة طارئة",
}


@dataclass(frozen=True)
class TurnInput:
    """One caller turn plus metadata from the speech pipeline."""

    text: str
    confidence: float | None = None
    interrupted_after: str | None = None
    signals: Sequence[str] = ()


@dataclass(frozen=True)
class ToolActivity:
    name: str
    arguments: dict[str, Any]
    result: str
    is_error: bool


@dataclass(frozen=True)
class TurnDone:
    text: str
    handoff: HandoffSummary | None = None
    usage: dict[str, int] = field(default_factory=dict)


AgentEvent = TextDelta | ToolCallStarted | ToolActivity | TurnDone


class Agent:
    """Runs caller turns against an `LLMClient`, executing tools until the model answers.

    History is append-only: provider content is replayed verbatim, and an interrupted
    reply is recorded as the text actually produced before the interruption.
    """

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolExecutor,
        *,
        now: datetime,
        low_confidence: float = 0.55,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.history: list[Message] = []
        self.detector = HandoffDetector(low_confidence)
        self._system = [STATIC_SYSTEM_PROMPT, session_prompt(now)]
        self._low_confidence = low_confidence

    async def warm(self) -> None:
        """Pre-warm the model's prompt cache; failures only cost the optimization."""
        try:
            await self.llm.warm(system=self._system, tools=TOOL_SPECS)
        except LLMError as exc:
            log.info("cache warm-up skipped: %s", exc)

    async def respond(self, turn: TurnInput) -> AsyncGenerator[AgentEvent, None]:
        """Stream the agent's reply to one caller turn."""
        signals = [*self.detector.observe(turn.text, turn.confidence), *turn.signals]
        self.tools.caller_turns.append(turn.text)
        self.tools.signals.extend(signals)
        handoff_before = self.tools.handoff
        self.history.append(UserMessage(self.render(turn, signals)))
        if (emergency := detect_emergency(turn.text)) is not None:
            async for escalation in self._escalate_emergency(emergency, turn.text):
                yield escalation
            return

        spoken: list[str] = []
        usage: dict[str, int] = {}
        for _ in range(MAX_STEPS):
            try:
                response = None
                async with aclosing(self._step(spoken)) as step:
                    async for event in step:
                        if isinstance(event, LLMResponse):
                            response = event
                        else:
                            yield event
            except LLMError as exc:
                log.warning("LLM call failed: %s", exc)
                spoken.append(ERROR_TEXT)
                self.history.append(AssistantMessage(ERROR_TEXT))
                yield TextDelta(ERROR_TEXT)
                break
            assert response is not None
            for key, value in response.usage.items():
                usage[key] = usage.get(key, 0) + value
            if response.stop_reason == "refusal":
                spoken.append(REFUSAL_TEXT)
                self.history.append(AssistantMessage(REFUSAL_TEXT))
                yield TextDelta(REFUSAL_TEXT)
                break
            message = response.message
            if not message.tool_calls:
                self.history.append(message)
                break
            # Tools are synchronous: the call and its results enter history together,
            # so a cancellation can never separate them.
            results = [self.tools.execute(call) for call in message.tool_calls]
            self.history += [message, ToolResultsMessage(results)]
            for call, result in zip(message.tool_calls, results, strict=True):
                yield ToolActivity(call.name, call.arguments, result.content, result.is_error)

        handoff = self.tools.handoff if self.tools.handoff is not handoff_before else None
        yield TurnDone("".join(spoken).strip(), handoff, usage)

    async def _step(
        self, spoken: list[str]
    ) -> AsyncGenerator[TextDelta | ToolCallStarted | LLMResponse, None]:
        """One model call. If interrupted mid-stream, keep what was said so far in history."""
        partial: list[str] = []
        completed = False
        stream = self.llm.stream(system=self._system, messages=self.history, tools=TOOL_SPECS)
        try:
            async with aclosing(stream) as events:
                async for event in events:
                    if isinstance(event, TextDelta):
                        partial.append(event.text)
                        spoken.append(event.text)
                    completed = completed or isinstance(event, LLMResponse)
                    yield event
        finally:
            said = "".join(partial).strip()
            if not completed and said:
                self.history.append(AssistantMessage(said))

    async def _escalate_emergency(
        self, category: str, text: str
    ) -> AsyncGenerator[AgentEvent, None]:
        """Skip the model: give the fixed safety message and open an urgent handoff."""
        call = ToolCall(
            "emergency",
            "handoff_to_human",
            {
                "reason": "emergency",
                "intent": "emergency",
                "summary": f"حالة طارئة محتملة ({_EMERGENCY_AR[category]}). "
                f"قال المتصل: «{text}». نُصح بالاتصال على ٩٩٧ أو التوجه لأقرب طوارئ.",
            },
        )
        result = self.tools.execute(call)
        message = caller_message("emergency")
        self.history.append(AssistantMessage(message))
        yield ToolActivity(call.name, call.arguments, result.content, result.is_error)
        yield TextDelta(message)
        yield TurnDone(message, self.tools.handoff)

    def render(self, turn: TurnInput, signals: Sequence[str] = ()) -> str:
        """Caller text plus a [context] block of deterministic hints."""
        lines = annotate(turn.text, self.tools.today, CLOSED_WEEKDAYS).lines()
        if turn.confidence is not None and turn.confidence < self._low_confidence:
            lines.append(f"speech recognition confidence {turn.confidence:.2f} (low)")
        if turn.interrupted_after is not None:
            lines.append(f'caller interrupted you; they only heard: "{turn.interrupted_after}"')
        lines += [f"signal: {s}" for s in signals]
        if not lines:
            return turn.text
        hints = "\n".join(f"- {line}" for line in lines)
        return f"{turn.text}\n\n[context]\n{hints}\n[/context]"
