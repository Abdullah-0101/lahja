"""Application settings loaded from environment variables and `.env`."""

from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Provider keys are optional so tests run offline."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Providers
    stt_provider: Literal["azure", "deepgram", "whisper"] = "azure"
    tts_provider: Literal["azure", "elevenlabs"] = "azure"
    llm_provider: Literal["anthropic", "ollama"] = "anthropic"

    # Anthropic
    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_max_tokens: int = 4096

    # Ollama (local, free): any model with the "tools" capability
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "gemma4:12b"
    ollama_num_ctx: int = 16_384
    # Without thinking, a 12B local model skips the read-back-then-confirm protocol and
    # invents booking confirmations; with it, replies start ~3 s later.
    ollama_think: bool = True
    ollama_keep_alive: str = "30m"

    # Azure Speech (STT + TTS)
    azure_speech_key: SecretStr | None = None
    azure_speech_region: str = "uaenorth"
    azure_stt_languages: str = "ar-SA"
    azure_tts_voice: str = "ar-SA-HamedNeural"
    azure_segmentation_silence_ms: int = 500

    # Deepgram
    deepgram_api_key: SecretStr | None = None
    deepgram_model: str = "nova-3"
    deepgram_language: str = "ar"

    # ElevenLabs
    elevenlabs_api_key: SecretStr | None = None
    elevenlabs_voice_id: str = "EXAVITQu4vr4xnSDxMaL"
    elevenlabs_model: str = "eleven_flash_v2_5"

    # Local whisper fallback
    whisper_model: str = "small"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # Audio
    stt_sample_rate: int = 16_000
    tts_sample_rate: int = 24_000

    # Dialog behaviour
    barge_in_min_chars: int = 2
    low_confidence_threshold: float = 0.55

    # Clinic / storage
    database_url: str = "sqlite:///./data/lahja.db"
    clinic_timezone: str = "Asia/Riyadh"
    booking_horizon_days: int = 30
    lahja_today: date | None = Field(default=None, description="Override 'today' (evals, demos).")

    host: str = "127.0.0.1"
    port: int = 8000

    @property
    def llm_label(self) -> str:
        """The model actually in use, for reports and logs."""
        if self.llm_provider == "ollama":
            return f"ollama/{self.ollama_model}"
        return self.llm_model

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.clinic_timezone)

    def now(self) -> datetime:
        """Current clinic-local time, honouring the `LAHJA_TODAY` override."""
        now = datetime.now(self.tz)
        if self.lahja_today is None:
            return now
        return now.replace(
            year=self.lahja_today.year, month=self.lahja_today.month, day=self.lahja_today.day
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
