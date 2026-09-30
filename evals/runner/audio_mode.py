"""Audio mode: synthesized caller speech streamed in real time through the full pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import deque
from contextlib import aclosing
from pathlib import Path
from typing import Any

import numpy as np

from evals.runner.results import ScenarioResult, TurnRecord, finish
from evals.runner.scenario import Scenario
from evals.runner.world import build_world
from lahja.llm.base import LLMClient
from lahja.pipeline.session import VoiceSession
from lahja.stt.base import STTProvider
from lahja.tts.base import TTSProvider

FRAME_SECONDS = 0.02
RATE = 16_000
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "audio"
TURN_TIMEOUT = 45.0


class CallerVoice:
    """Synthesizes caller turns with a different voice (16 kHz), cached on disk."""

    def __init__(self, tts: TTSProvider, voice_id: str, cache_dir: Path = CACHE_DIR) -> None:
        assert tts.sample_rate == RATE
        self._tts = tts
        self._voice = voice_id
        self._cache = cache_dir

    async def audio(self, text: str, noise_snr_db: float | None) -> bytes:
        key = hashlib.sha1(f"{self._voice}|{text}".encode()).hexdigest()
        path = self._cache / f"{key}.pcm"
        if path.exists():
            pcm = path.read_bytes()
        else:
            async with aclosing(self._tts.synthesize(text)) as chunks:
                pcm = b"".join([c async for c in chunks])
            self._cache.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pcm)
        return add_noise(pcm, noise_snr_db, seed=int(key[:8], 16)) if noise_snr_db else pcm


def add_noise(pcm: bytes, snr_db: float, seed: int) -> bytes:
    """Mix in white noise at the given signal-to-noise ratio (deterministic per text)."""
    signal = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    power = np.mean(signal[np.abs(signal) > 200] ** 2) if np.any(np.abs(signal) > 200) else 1.0
    noise = np.random.default_rng(seed).normal(
        0.0, np.sqrt(power / 10 ** (snr_db / 10)), len(signal)
    )
    return np.clip(signal + noise, -32768, 32767).astype(np.int16).tobytes()


class _Transport:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._changed = asyncio.Event()

    async def send_json(self, data: dict[str, Any]) -> None:
        self.events.append(data)
        self._changed.set()

    async def send_bytes(self, data: bytes) -> None:
        pass

    def count(self, kind: str) -> int:
        return sum(e["type"] == kind for e in self.events)

    async def wait_count(self, kind: str, count: int) -> None:
        while self.count(kind) < count:
            self._changed.clear()
            await self._changed.wait()


class _AudioPump:
    """Feeds one 20 ms frame every 20 ms: queued caller speech, otherwise silence."""

    def __init__(self, session: VoiceSession) -> None:
        self._session = session
        self._frames: deque[bytes] = deque()
        self._silence = b"\x00\x00" * int(RATE * FRAME_SECONDS)

    def say(self, pcm: bytes) -> None:
        step = len(self._silence)
        self._frames.extend(
            pcm[i : i + step].ljust(step, b"\x00") for i in range(0, len(pcm), step)
        )

    async def run(self) -> None:
        deadline = time.perf_counter()
        while True:
            frame = self._frames.popleft() if self._frames else self._silence
            await self._session.feed_audio(frame)
            deadline += FRAME_SECONDS
            await asyncio.sleep(max(0.0, deadline - time.perf_counter()))


async def _until_quiet(session: VoiceSession) -> None:
    """Let the caller hear the whole reply before speaking again (no accidental barge-in)."""
    await session.wait_idle()


async def run_audio(
    scenario: Scenario,
    llm: LLMClient,
    stt: STTProvider,
    tts: TTSProvider,
    caller: CallerVoice,
) -> ScenarioResult:
    world = build_world(scenario)
    agent = world.agent(llm)
    transport = _Transport()
    session = VoiceSession(agent, transport, stt=stt, tts=tts, sample_rate=RATE)
    turns: list[TurnRecord] = []
    error = None
    await session.start()
    feeder = _AudioPump(session)
    pump = asyncio.create_task(feeder.run())
    try:
        await asyncio.wait_for(_until_quiet(session), TURN_TIMEOUT)
        for turn in scenario.turns:
            record = TurnRecord(user=turn.text)
            mark = len(transport.events)
            done = transport.count("latency")
            feeder.say(await caller.audio(turn.text, scenario.noise_snr_db))
            await asyncio.wait_for(transport.wait_count("latency", done + 1), TURN_TIMEOUT)
            await asyncio.wait_for(_until_quiet(session), TURN_TIMEOUT)
            new = transport.events[mark:]
            record.heard = " ".join(
                e["text"] for e in new if e["type"] == "transcript" and e["kind"] == "final"
            )
            record.reply = " ".join(e["text"] for e in new if e["type"] == "agent_done")
            record.tools = [{"name": e["name"], "ok": e["ok"]} for e in new if e["type"] == "tool"]
            record.latency = next(e["turn"] for e in reversed(new) if e["type"] == "latency")
            turns.append(record)
            if agent.tools.handoff is not None:
                break
    except TimeoutError:
        error = "timed out waiting for the agent"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        pump.cancel()
        await session.close()
    return finish(scenario, "audio", world, agent, turns, error)
