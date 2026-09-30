from __future__ import annotations

import asyncio
from contextlib import aclosing
from datetime import datetime, timedelta

from lahja.booking import SqlCalendar
from lahja.llm.agent import (
    ERROR_TEXT,
    REFUSAL_TEXT,
    Agent,
    AgentEvent,
    ToolActivity,
    TurnDone,
    TurnInput,
)
from lahja.llm.base import AssistantMessage, LLMError, TextDelta, ToolResultsMessage, UserMessage
from lahja.tools.executor import ToolExecutor
from tests.conftest import TODAY
from tests.fakes import Reply, ScriptedLLM

NOW = datetime.combine(TODAY, datetime.min.time()).replace(hour=10)
MONDAY = (TODAY + timedelta(days=1)).isoformat()


def make_agent(calendar: SqlCalendar, replies: list[Reply]) -> tuple[Agent, ScriptedLLM]:
    llm = ScriptedLLM(replies)
    return Agent(llm, ToolExecutor(calendar, now=NOW, horizon_days=14), now=NOW), llm


async def collect(agent: Agent, turn: TurnInput) -> list[AgentEvent]:
    async with aclosing(agent.respond(turn)) as events:
        return [e async for e in events]


async def test_full_booking_conversation(calendar: SqlCalendar) -> None:
    booking = {
        "patient_name": "محمد الغامدي",
        "date": MONDAY,
        "time": "16:00",
        "service": "cleaning",
    }
    check = {"date": MONDAY, "service": "cleaning"}
    agent, llm = make_agent(calendar, [
        Reply("لحظة أشيك لك", tools=[("check_availability", check)]),
        Reply("فيه الساعة أربع العصر، يناسبك؟ وش الاسم الكريم؟"),
        Reply(tools=[("book_appointment", {**booking, "confirmed": False})]),
        Reply("بحجز لك تنظيف بكرة الساعة أربع العصر باسم محمد الغامدي. أأكد؟"),
        Reply(tools=[("book_appointment", {**booking, "confirmed": True})]),
        Reply("تم الحجز، رقم حجزك واحد اثنين ثلاثة أربعة."),
    ])  # fmt: skip

    first = await collect(agent, TurnInput("أبي أحجز تنظيف بكرة العصر"))
    assert [type(e).__name__ for e in first][-2:] == ["TextDelta", "TurnDone"]
    assert any(isinstance(e, ToolActivity) and e.name == "check_availability" for e in first)
    done = first[-1]
    assert isinstance(done, TurnDone)
    assert done.text.startswith("لحظة أشيك لك") and "يناسبك" in done.text

    await collect(agent, TurnInput("اسمي محمد الغامدي، والساعة أربع تمام"))
    await collect(agent, TurnInput("إيه أكد"))
    assert len(calendar.find_appointments(patient_name="محمد الغامدي")) == 1

    # History alternates user / assistant(tool_use) / tool results / assistant(text) per step.
    kinds = [type(m).__name__ for m in agent.history[:4]]
    assert kinds == ["UserMessage", "AssistantMessage", "ToolResultsMessage", "AssistantMessage"]
    # The model saw deterministic date hints appended to the caller's words.
    first_user = llm.seen[0][0]
    assert isinstance(first_user, UserMessage)
    assert '- date "بكره" → 2026-10-05 (الاثنين)' in first_user.text
    assert '- time window "العصر" → 15:00-18:00' in first_user.text


async def test_context_block_includes_confidence_interruption_and_signals(
    calendar: SqlCalendar,
) -> None:
    agent, _ = make_agent(calendar, [])
    rendered = agent.render(
        TurnInput(
            "ايه", confidence=0.31, interrupted_after="بحجز لك", signals=["caller is frustrated"]
        )
    )
    assert rendered == (
        "ايه\n\n[context]\n"
        "- speech recognition confidence 0.31 (low)\n"
        '- caller interrupted you; they only heard: "بحجز لك"\n'
        "- signal: caller is frustrated\n[/context]"
    )
    assert agent.render(TurnInput("مرحبا", confidence=0.95)) == "مرحبا"


async def test_cancellation_keeps_only_what_was_said(calendar: SqlCalendar) -> None:
    agent, _ = make_agent(calendar, [Reply("هلا والله كيف أقدر أخدمك اليوم", chunk_delay=0.01)])
    received: list[str] = []
    two_words = asyncio.Event()

    async def consume() -> None:
        async with aclosing(agent.respond(TurnInput("السلام عليكم"))) as events:
            async for event in events:
                if isinstance(event, TextDelta):
                    received.append(event.text)
                    if len(received) == 2:
                        two_words.set()

    task = asyncio.create_task(consume())
    await two_words.wait()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    last = agent.history[-1]
    assert isinstance(last, AssistantMessage) and last.raw is None
    assert last.text == "".join(received).strip()
    assert not last.text.endswith("اليوم")


async def test_refusal_and_llm_error_fallbacks(calendar: SqlCalendar) -> None:
    agent, _ = make_agent(calendar, [Reply("", stop_reason="refusal")])
    events = await collect(agent, TurnInput("..."))
    assert isinstance(events[-1], TurnDone) and events[-1].text == REFUSAL_TEXT

    class Broken(ScriptedLLM):
        async def stream(self, **kwargs):  # type: ignore[no-untyped-def,override]
            raise LLMError("down")
            yield  # pragma: no cover

    broken = Agent(Broken([]), ToolExecutor(calendar, now=NOW), now=NOW)
    events = await collect(broken, TurnInput("مرحبا"))
    assert isinstance(events[-1], TurnDone) and events[-1].text == ERROR_TEXT
    assert isinstance(broken.history[-1], AssistantMessage)


async def test_tool_errors_are_returned_to_the_model(calendar: SqlCalendar) -> None:
    agent, _ = make_agent(calendar, [
        Reply(tools=[("check_availability", {"date": "2020-01-01"})]),
        Reply("هذا التاريخ فات، تبي يوم ثاني؟"),
    ])  # fmt: skip
    events = await collect(agent, TurnInput("أبي موعد"))
    activity = next(e for e in events if isinstance(e, ToolActivity))
    assert activity.is_error and '"past_date"' in activity.result
    results = agent.history[2]
    assert isinstance(results, ToolResultsMessage) and results.results[0].is_error


async def test_handoff_is_reported_once(calendar: SqlCalendar) -> None:
    handoff = {"reason": "user_request", "intent": "other", "summary": "طلب موظف."}
    agent, _ = make_agent(calendar, [
        Reply(tools=[("handoff_to_human", handoff)]),
        Reply("أبشر، حوّلتك لزميل."),
        Reply("حاضر."),
    ])  # fmt: skip
    first = await collect(agent, TurnInput("أبي أكلم موظف"))
    assert isinstance(first[-1], TurnDone) and first[-1].handoff is not None
    second = await collect(agent, TurnInput("شكرا"))
    assert isinstance(second[-1], TurnDone) and second[-1].handoff is None
