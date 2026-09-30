"""Streaming text-to-speech interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator


class TTSError(Exception):
    """The provider rejected or failed a synthesis request."""


class TTSProvider(ABC):
    """Synthesizes text to 16-bit little-endian mono PCM at `sample_rate`."""

    sample_rate: int

    @abstractmethod
    def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        """Yield PCM chunks as soon as the provider produces them."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release network resources."""


async def even_chunks(chunks: AsyncIterator[bytes]) -> AsyncGenerator[bytes, None]:
    """Re-chunk a byte stream so no chunk splits a 16-bit sample."""
    carry = b""
    async for chunk in chunks:
        data = carry + chunk
        cut = len(data) - len(data) % 2
        carry = data[cut:]
        if cut:
            yield data[:cut]
