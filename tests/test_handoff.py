from __future__ import annotations

from contextlib import aclosing
from datetime import datetime, time

import pytest

from lahja.booking import SqlCalendar
from lahja.handoff.detector import HandoffDetector
from lahja.handoff.safety import detect_emergency
from lahja.llm.agent import Agent, ToolActivity, TurnDone, TurnInput
from lahja.llm.base import UserMessage
from lahja.pipeline.session import VoiceSession
from lahja.stt.base import TranscriptEvent, TranscriptKind
from lahja.tools.executor import ToolExecutor
from tests.conftest import TODAY
from tests.fakes import FakeSTT, FakeTTS, RecordingTransport, Reply, ScriptedLLM

NOW = datetime.combine(TODAY, time(10))


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("عندي نزيف من ساعة ما وقف بعد الخلع", "severe_bleeding"),
        ("الدم ما يبي يوقف", "severe_bleeding"),
        ("ولدي طاح وانكسر سنه وفيه دم كثير", "severe_bleeding"),
        ("my gum is bleeding heavily after the extraction", "severe_bleeding"),
        ("وجهي متورم ومو قادر ابلع", "airway"),
        ("ما اقدر اتنفس زين من التورم", "airway"),
        ("there's swelling near my eye", "airway"),
        ("طحت وانضربت على فكي وأحس انه انكسر", "trauma"),
        ("هذي حالة طارئة", "explicit"),
        ("it's an emergency", "explicit"),
    ],
)
def test_emergencies_are_detected(text: str, category: str) -> None:
    assert detect_emergency(text) == category


@pytest.mark.parametrize(
    "text",
    [
        "عندي نزيف بسيط في اللثة وقت التفريش",
        "ضرسي يوجعني شوي",
        "أبي أحجز تنظيف",
        "عندي تورم بسيط في اللثة",
        "bleeding gums when I brush",
    ],
)
def test_non_emergencies_are_not_escalated(text: str) -> None:
    assert detect_emergency(text) is None


def test_detector_signals() -> None:
    detector = HandoffDetector(low_confidence=0.55)
    assert detector.observe("أبي أكلم موظف لو سمحت", 0.9) == [
        "caller asked for a human; call handoff_to_human now"
    ]
    assert detector.observe("can I talk to a real person", None)[0].startswith("caller asked")
    assert "frustrated" in detector.observe("يا أخي ما فهمت علي", 0.9)[0]
    assert detector.observe("ممم", 0.3) == []
    streak = detector.observe("اه", 0.4)
    assert streak and "unclear 2 turns in a row" in streak[0]
    assert detector.observe("تمام", 0.95) == []


async def test_emergency_skips_the_model(calendar: SqlCalendar) -> None:
    llm = ScriptedLLM([])  # any model call would fail: the script is empty
    agent = Agent(llm, ToolExecutor(calendar, now=NOW), now=NOW)
    async with aclosing(agent.respond(TurnInput("عندي نزيف ما وقف من ساعة"))) as stream:
        events = [e async for e in stream]
    tool = next(e for e in events if isinstance(e, ToolActivity))
    done = events[-1]
    assert tool.name == "handoff_to_human" and not tool.is_error
    assert isinstance(done, TurnDone) and "٩٩٧" in done.text
    assert done.handoff is not None and done.handoff.priority == "urgent"
    assert done.handoff.reason == "emergency" and llm.seen == []


async def test_frustration_signal_reaches_the_model(calendar: SqlCalendar) -> None:
    llm = ScriptedLLM([Reply("المعذرة منك، تبي أحولك لزميل؟")])
    agent = Agent(llm, ToolExecutor(calendar, now=NOW), now=NOW)
    async with aclosing(agent.respond(TurnInput("زهقت، ما تفهم علي"))) as stream:
        _ = [e async for e in stream]
    message = llm.seen[0][-1]
    assert isinstance(message, UserMessage) and "signal: caller sounds frustrated" in message.text


async def test_barge_in_stops_audio_and_tells_the_model(calendar: SqlCalendar) -> None:
    long_reply = "أبشر، عندنا مواعيد كثيرة بكرة. " * 6
    llm = ScriptedLLM([Reply(long_reply), Reply("تمام، الخميس إذن.")])
    agent = Agent(llm, ToolExecutor(calendar, now=NOW), now=NOW)
    stt, transport, tts = FakeSTT(), RecordingTransport(), FakeTTS(delay=0.01)
    session = VoiceSession(agent, transport, stt=stt, tts=tts)
    await session.start()
    await transport.wait_for("agent_done")  # greeting text sent
    assert stt.stream is not None

    stt.stream.emit(TranscriptEvent(TranscriptKind.FINAL, "وش عندكم بكرة؟", 0.9))
    await transport.wait_for_audio(4)  # greeting (2 chunks) + first reply phrase
    assert session.speaking
    # The first question already cut the greeting short; count from here.
    clears, barge_ins = len(transport.of_type("clear_audio")), session.barge_ins
    stt.stream.emit(TranscriptEvent(TranscriptKind.PARTIAL, "لا لا"))
    await transport.wait_for("clear_audio", count=clears + 1)
    assert not session.speaking and session.barge_ins == barge_ins + 1

    stt.stream.emit(TranscriptEvent(TranscriptKind.FINAL, "لا، أبي الخميس", 0.9))
    await transport.wait_for("latency", count=1, seconds=3)
    await session.close()

    interrupted_turn = llm.seen[1][-1]
    assert isinstance(interrupted_turn, UserMessage)
    assert "caller interrupted you; they only heard:" in interrupted_turn.text
    heard = interrupted_turn.text.split('heard: "')[1].split('"')[0]
    assert long_reply.startswith(heard) and len(heard) < len(long_reply.strip())
