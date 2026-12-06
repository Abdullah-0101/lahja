"""Composition root: builds config-selected providers and per-conversation agents."""

from __future__ import annotations

from datetime import datetime

from pydantic import SecretStr

from lahja.booking import SqlCalendar, build_calendar
from lahja.config import Settings
from lahja.llm.agent import Agent
from lahja.llm.base import LLMClient
from lahja.stt.base import STTProvider
from lahja.tools.executor import ToolExecutor
from lahja.tts.base import TTSProvider


def secret(value: SecretStr | None) -> str | None:
    """Unwrap an optional secret; empty strings (blank .env entries) count as missing."""
    return (value.get_secret_value() or None) if value is not None else None


def create_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "ollama":
        from lahja.llm.ollama import OllamaLLM

        return OllamaLLM(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            num_ctx=settings.ollama_num_ctx,
            max_tokens=settings.llm_max_tokens,
            think=settings.ollama_think,
            keep_alive=settings.ollama_keep_alive,
        )
    from lahja.llm.claude import ClaudeLLM

    return ClaudeLLM(
        api_key=secret(settings.anthropic_api_key),
        model=settings.llm_model,
        effort=settings.llm_effort,
        max_tokens=settings.llm_max_tokens,
    )


def create_stt(settings: Settings) -> STTProvider | None:
    """The configured STT provider, or None when its key is missing (text-only mode)."""
    if settings.stt_provider == "azure":
        if not (key := secret(settings.azure_speech_key)):
            return None
        from lahja.stt.azure import AzureSTT

        return AzureSTT(
            key=key,
            region=settings.azure_speech_region,
            languages=[lang.strip() for lang in settings.azure_stt_languages.split(",")],
            segmentation_silence_ms=settings.azure_segmentation_silence_ms,
        )
    if settings.stt_provider == "deepgram":
        if not (key := secret(settings.deepgram_api_key)):
            return None
        from lahja.stt.deepgram import DeepgramSTT

        return DeepgramSTT(
            key=key, model=settings.deepgram_model, language=settings.deepgram_language
        )
    from lahja.stt.whisper import WhisperSTT

    return WhisperSTT(
        model=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )


def create_tts(settings: Settings) -> TTSProvider | None:
    """The configured TTS provider, or None when its key is missing (text-only mode)."""
    if settings.tts_provider == "azure":
        if not (key := secret(settings.azure_speech_key)):
            return None
        from lahja.tts.azure import AzureTTS

        return AzureTTS(
            key=key,
            region=settings.azure_speech_region,
            voice=settings.azure_tts_voice,
            sample_rate=settings.tts_sample_rate,
        )
    if not (key := secret(settings.elevenlabs_api_key)):
        return None
    from lahja.tts.elevenlabs import ElevenLabsTTS

    return ElevenLabsTTS(
        key=key,
        voice_id=settings.elevenlabs_voice_id,
        model=settings.elevenlabs_model,
        sample_rate=settings.tts_sample_rate,
    )


def create_calendar(settings: Settings) -> SqlCalendar:
    return build_calendar(
        settings.database_url,
        first_day=settings.now().date(),
        horizon_days=settings.booking_horizon_days + 1,
        fill_ratio=0.35,
    )


def create_agent(
    settings: Settings, llm: LLMClient, calendar: SqlCalendar, now: datetime | None = None
) -> Agent:
    """A fresh agent for one conversation. `now` defaults to clinic-local time."""
    now = (now or settings.now()).replace(tzinfo=None)
    tools = ToolExecutor(calendar, now=now, horizon_days=settings.booking_horizon_days)
    return Agent(llm, tools, now=now, low_confidence=settings.low_confidence_threshold)
