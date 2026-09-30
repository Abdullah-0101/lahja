"""Azure neural TTS over the REST API, streamed as raw PCM."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from xml.sax.saxutils import escape

import httpx2

from lahja.tts.base import TTSError, TTSProvider, even_chunks

_FORMATS = {
    16_000: "raw-16khz-16bit-mono-pcm",
    24_000: "raw-24khz-16bit-mono-pcm",
    48_000: "raw-48khz-16bit-mono-pcm",
}


class AzureTTS(TTSProvider):
    def __init__(self, *, key: str, region: str, voice: str, sample_rate: int = 24_000) -> None:
        self.sample_rate = sample_rate
        self._voice = voice
        self._lang = "-".join(voice.split("-")[:2])
        self._url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
        self._headers = {
            "Ocp-Apim-Subscription-Key": key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": _FORMATS[sample_rate],
            "User-Agent": "lahja",
        }
        # A long-lived client keeps the TLS connection warm between phrases.
        self._client = httpx2.AsyncClient(timeout=httpx2.Timeout(10.0, connect=5.0))

    async def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        ssml = (
            f"<speak version='1.0' xml:lang='{self._lang}' "
            "xmlns='http://www.w3.org/2001/10/synthesis'>"
            f"<voice name='{self._voice}'>{escape(text)}</voice></speak>"
        )
        try:
            async with self._client.stream(
                "POST", self._url, content=ssml.encode("utf-8"), headers=self._headers
            ) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")[:200]
                    raise TTSError(f"Azure TTS {response.status_code}: {detail}")
                async for chunk in even_chunks(response.aiter_bytes()):
                    yield chunk
        except httpx2.HTTPError as exc:
            raise TTSError(f"Azure TTS request failed: {exc}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()
