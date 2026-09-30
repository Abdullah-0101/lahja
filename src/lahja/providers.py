"""Composition root: builds config-selected providers and per-conversation agents."""

from __future__ import annotations

from datetime import datetime

from pydantic import SecretStr

from lahja.booking import SqlCalendar, build_calendar
from lahja.config import Settings
from lahja.llm.agent import Agent
from lahja.llm.base import LLMClient
from lahja.tools.executor import ToolExecutor


def secret(value: SecretStr | None) -> str | None:
    """Unwrap an optional secret; empty strings (blank .env entries) count as missing."""
    return (value.get_secret_value() or None) if value is not None else None


def create_llm(settings: Settings) -> LLMClient:
    from lahja.llm.claude import ClaudeLLM

    return ClaudeLLM(
        api_key=secret(settings.anthropic_api_key),
        model=settings.llm_model,
        effort=settings.llm_effort,
        max_tokens=settings.llm_max_tokens,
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
