"""Streaming text-to-speech interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


class TTSProvider(ABC):
    """Synthesizes text to 16-bit little-endian mono PCM at `sample_rate`."""

    sample_rate: int

    @abstractmethod
    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Yield PCM chunks as soon as the provider produces them."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release network resources."""
