from __future__ import annotations

from datetime import datetime, time, timedelta

import pytest

from lahja.booking import SqlCalendar
from lahja.llm.agent import Agent
from lahja.llm.prompts import GREETING
from lahja.pipeline.audio import AudioClock
from lahja.pipeline.chunker import PhraseChunker
from lahja.pipeline.latency import LatencyStats, TurnLatency
from lahja.pipeline.session import VoiceSession
from lahja.stt.base import TranscriptEvent, TranscriptKind
from lahja.stt.vad import EnergyVAD
from lahja.tools.executor import ToolExecutor
from tests.conftest import TODAY
from tests.fakes import FakeSTT, FakeTTS, RecordingTransport, Reply, ScriptedLLM

NOW = datetime.combine(TODAY, time(10))
MONDAY = (TODAY + timedelta(days=1)).isoformat()


def test_chunker_releases_first_phrase_early_and_keeps_clock_times() -> None:
    chunker = PhraseChunker()
    out: list[str] = []
    for token in ["هلا ", "والله! ", "عندنا ", "موعد ", "الساعة ", "16:30 ", "بكرة، ", "يناسبك؟"]:
        out += chunker.push(token)
    assert out == ["هلا والله!"]
    assert chunker.flush() == "عندنا موعد الساعة 16:30 بكرة، يناسبك؟"
    assert chunker.flush() is None


def test_chunker_splits_long_text_without_punctuation() -> None:
    chunker = PhraseChunker(max_chars=40)
    phrases = chunker.push("كلمة " * 20)
    assert phrases and all(len(p) <= 40 for p in phrases)


def test_audio_clock_maps_stream_offsets_to_arrival() -> None:
    clock = AudioClock(16_000)
    for _ in range(50):  # one second in 20 ms frames
        clock.advance(640)
    assert clock.position == pytest.approx(1.0)
    first = clock.arrival_time(0.01)
    last = clock.arrival_time(1.0)
    assert first is not None and last is not None and first <= last


def test_latency_breakdown_and_percentiles() -> None:
    turn = TurnLatency(speech_end=10.0)
    for stage, at in [("stt_final", 10.4), ("llm_first_token", 10.9), ("first_phrase", 11.0),
                      ("tts_request", 11.0), ("first_audio", 11.2)]:  # fmt: skip
        turn.mark(stage, at)
    turn.mark("first_audio", 99.0)  # later marks are ignored
    assert turn.as_dict() == {
        "stt_ms": 400.0,
        "llm_ttft_ms": 500.0,
        "llm_phrase_ms": 600.0,
        "tts_ms": 200.0,
        "e2e_ms": 1200.0,
    }
    stats = LatencyStats()
    stats.add(turn)
    assert stats.summary()["e2e_ms"] == {"p50": 1200.0, "p95": 1200.0}


def test_energy_vad_detects_speech_start_and_end() -> None:
    import numpy as np

    vad = EnergyVAD(16_000)
    silence = np.zeros(16_000, dtype=np.int16).tobytes()
    tone = (np.sin(np.arange(8_000) / 5) * 8_000).astype(np.int16).tobytes()
    events = vad.process(silence) + vad.process(tone) + vad.process(silence)
    assert [e.kind for e in events] == ["start", "end"]
    assert events[0].sample == pytest.approx(16_000, abs=320)
    assert events[1].sample == pytest.approx(24_000, abs=320)


def make_session(
    calendar: SqlCalendar, replies: list[Reply], *, stt: FakeSTT | None = None
) -> tuple[VoiceSession, RecordingTransport, FakeTTS]:
    agent = Agent(ScriptedLLM(replies), ToolExecutor(calendar, now=NOW), now=NOW)
    transport, tts = RecordingTransport(), FakeTTS()
    return VoiceSession(agent, transport, stt=stt, tts=tts), transport, tts


async def test_session_greets_then_answers_typed_text(calendar: SqlCalendar) -> None:
    session, transport, tts = make_session(
        calendar, [Reply("هلا فيك! أبشر، وش الخدمة اللي تبيها؟")]
    )
    await session.start()
    await transport.wait_for("agent_done")
    await session.feed_text("أبي موعد")
    latency = await transport.wait_for("latency")
    await session.close()

    ready = transport.of_type("ready")[0]
    assert ready == {"type": "ready", "llm_ready": True, "voice_in": False, "voice_out": True,
                     "tts_sample_rate": 16_000}  # fmt: skip
    assert GREETING in tts.phrases
    assert "هلا فيك! أبشر،" in tts.phrases and "وش الخدمة اللي تبيها؟" in tts.phrases
    assert transport.of_type("agent_done")[-1]["text"] == "هلا فيك! أبشر، وش الخدمة اللي تبيها؟"
    assert latency["turn"]["llm_ttft_ms"] is not None and latency["turn"]["tts_ms"] is not None
    assert latency["turn"]["e2e_ms"] is None  # typed input has no speech timing
    assert transport.audio


async def test_voice_turn_measures_end_to_end(calendar: SqlCalendar) -> None:
    stt = FakeSTT()
    session, transport, _ = make_session(calendar, [Reply("تمام، لحظة.")], stt=stt)
    await session.start()
    await transport.wait_for("agent_done")
    for _ in range(50):
        await session.feed_audio(b"\x00\x00" * 320)
    assert stt.stream is not None and len(stt.stream.audio) == 50 * 640
    stt.stream.emit(TranscriptEvent(TranscriptKind.PARTIAL, "أبي"))
    stt.stream.emit(TranscriptEvent(TranscriptKind.FINAL, "أبي موعد", 0.9, audio_end_s=0.9))
    latency = await transport.wait_for("latency")
    await session.close()
    assert transport.of_type("transcript")[0] == {
        "type": "transcript",
        "kind": "partial",
        "text": "أبي",
    }
    assert latency["turn"]["stt_ms"] is not None and latency["turn"]["e2e_ms"] is not None


async def test_filler_plays_when_the_model_calls_a_tool_first(calendar: SqlCalendar) -> None:
    session, transport, tts = make_session(calendar, [
        Reply(tools=[("check_availability", {"date": MONDAY})]),
        Reply("فيه الساعة أربع العصر."),
    ])  # fmt: skip
    await session.start()
    await transport.wait_for("agent_done")
    await session.feed_text("وش عندكم بكرة؟")
    latency = await transport.wait_for("latency")
    await session.close()
    assert transport.of_type("tool") == [{"type": "tool", "name": "check_availability", "ok": True}]
    assert latency["filler"] is True
    assert tts.phrases[-1] == "فيه الساعة أربع العصر."
