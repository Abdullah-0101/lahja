"""ElevenLabs streaming TTS (flash model), raw PCM output."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import httpx2

from lahja.tts.base import TTSError, TTSProvider, even_chunks


class ElevenLabsTTS(TTSProvider):
    def __init__(self, *, key: str, voice_id: str, model: str, sample_rate: int = 24_000) -> None:
        self.sample_rate = sample_rate
        self._url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
        self._params = {"output_format": f"pcm_{sample_rate}"}
        self._model = model
        self._client = httpx2.AsyncClient(
            headers={"xi-api-key": key}, timeout=httpx2.Timeout(10.0, connect=5.0)
        )

    async def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        body = {"text": text, "model_id": self._model}
        try:
            async with self._client.stream(
                "POST", self._url, params=self._params, json=body
            ) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")[:200]
                    raise TTSError(f"ElevenLabs {response.status_code}: {detail}")
                async for chunk in even_chunks(response.aiter_bytes()):
                    yield chunk
        except httpx2.HTTPError as exc:
            raise TTSError(f"ElevenLabs request failed: {exc}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()
