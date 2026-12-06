"""FastAPI app: static web UI, health endpoint, and the /ws voice endpoint."""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from lahja.config import get_settings
from lahja.pipeline.session import VoiceSession
from lahja.providers import (
    create_agent,
    create_calendar,
    create_llm,
    create_stt,
    create_tts,
)

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parents[3] / "web"


class WebSocketTransport:
    def __init__(self, ws: WebSocket) -> None:
        self._ws = ws

    async def send_json(self, data: dict[str, Any]) -> None:
        await self._ws.send_text(json.dumps(data, ensure_ascii=False))

    async def send_bytes(self, data: bytes) -> None:
        await self._ws.send_bytes(data)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.settings = settings
    app.state.calendar = create_calendar(settings)
    app.state.llm = create_llm(settings)
    app.state.stt = create_stt(settings)
    app.state.tts = create_tts(settings)
    if app.state.stt is None or app.state.tts is None:
        log.warning("Voice disabled (missing speech keys); the page works in text mode.")
    yield
    if app.state.tts is not None:
        await app.state.tts.aclose()


app = FastAPI(title="Lahja", lifespan=lifespan)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    settings = app.state.settings
    return {
        "ok": True,
        "llm": {
            "provider": settings.llm_provider,
            "model": settings.llm_label,
            "configured": app.state.llm.ready,
        },
        "stt": {"provider": settings.stt_provider, "configured": app.state.stt is not None},
        "tts": {"provider": settings.tts_provider, "configured": app.state.tts is not None},
    }


@app.websocket("/ws")
async def voice(ws: WebSocket) -> None:
    await ws.accept()
    state = ws.app.state
    session = VoiceSession(
        create_agent(state.settings, state.llm, state.calendar),
        WebSocketTransport(ws),
        stt=state.stt,
        tts=state.tts,
        sample_rate=state.settings.stt_sample_rate,
        barge_in_min_chars=state.settings.barge_in_min_chars,
    )
    try:
        await session.start()
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes"):
                await session.feed_audio(message["bytes"])
            elif message.get("text"):
                data = json.loads(message["text"])
                if data.get("type") == "text":
                    await session.feed_text(str(data.get("text", "")))
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("voice session failed")
        with contextlib.suppress(Exception):
            await ws.send_text(json.dumps({"type": "error", "message": "session failed"}))
    finally:
        await session.close()


class WebFiles(StaticFiles):
    """The web UI, revalidated on every load so a browser never mixes old and new files."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", WebFiles(directory=WEB_DIR, html=True), name="web")
