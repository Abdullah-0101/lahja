"""Text-only chat with the agent: `make chat`."""

from __future__ import annotations

import asyncio
import sys
from contextlib import aclosing

from lahja.config import get_settings
from lahja.llm.agent import ToolActivity, TurnDone, TurnInput
from lahja.llm.base import TextDelta
from lahja.llm.prompts import GREETING
from lahja.providers import create_agent, create_calendar, create_llm


async def main() -> None:
    settings = get_settings()
    agent = create_agent(settings, create_llm(settings), create_calendar(settings))
    print(f"لهجة: {GREETING}\n(Ctrl+C to quit)\n")
    while True:
        try:
            text = await asyncio.to_thread(input, "أنت: ")
        except (EOFError, KeyboardInterrupt):
            return
        if not text.strip():
            continue
        print("لهجة: ", end="", flush=True)
        async with aclosing(agent.respond(TurnInput(text))) as events:
            async for event in events:
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)
                elif isinstance(event, ToolActivity):
                    status = "✗" if event.is_error else "✓"
                    print(f"\n  [{status} {event.name}]", end="\n        ", flush=True)
                elif isinstance(event, TurnDone) and event.handoff:
                    print(f"\n  [handoff] {event.handoff.model_dump_json(indent=2)}")
        print("\n")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
