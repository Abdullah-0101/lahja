"""`python -m evals.runner`: run scenarios and write the report (see `make eval`)."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path

from evals.runner.audio_mode import CallerVoice, run_audio
from evals.runner.report import REPORT_DIR, build_report, update_readme, write_report
from evals.runner.results import ScenarioResult
from evals.runner.scenario import Scenario, load_scenarios
from evals.runner.text_mode import run_text
from lahja.config import get_settings
from lahja.providers import create_llm, create_stt, create_tts, secret

CALLER_VOICE = "ar-SA-ZariyahNeural"
README = Path(__file__).resolve().parents[2] / "README.md"


async def _run_all(
    scenarios: Sequence[Scenario],
    run: Callable[[Scenario], Awaitable[ScenarioResult]],
    concurrency: int,
) -> list[ScenarioResult]:
    gate = asyncio.Semaphore(concurrency)

    async def one(scenario: Scenario) -> ScenarioResult:
        async with gate:
            started = time.perf_counter()
            result = await run(scenario)
            mark = "✓" if result.success else "✗"
            detail = (
                ""
                if result.success
                else f"  {(result.error or '; '.join(result.grade.failures()))[:140]}"
            )
            elapsed = time.perf_counter() - started
            print(f"  {mark} {result.mode:5} {scenario.id:<16} {elapsed:5.1f}s{detail}")
            return result

    return list(await asyncio.gather(*(one(s) for s in scenarios)))


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["text", "audio", "all"], default="all")
    parser.add_argument("--only", help="comma-separated scenario ids")
    parser.add_argument("--category", help="run one category")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--audio-concurrency", type=int, default=3)
    parser.add_argument("--out", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)

    settings = get_settings()
    llm = create_llm(settings)
    if not llm.ready:
        print("ANTHROPIC_API_KEY is not set; add it to .env", file=sys.stderr)
        return 2
    scenarios = load_scenarios()
    if args.only:
        wanted = set(args.only.split(","))
        scenarios = [s for s in scenarios if s.id in wanted]
    if args.category:
        scenarios = [s for s in scenarios if s.category == args.category]

    started, clock = datetime.now().isoformat(timespec="seconds"), time.perf_counter()
    text: list[ScenarioResult] = []
    audio: list[ScenarioResult] = []
    if args.mode in ("text", "all"):
        print(f"Text mode: {len(scenarios)} scenarios")
        text = await _run_all(scenarios, lambda s: run_text(s, llm), args.concurrency)

    if args.mode in ("audio", "all"):
        stt, tts = create_stt(settings), create_tts(settings)
        azure_key = secret(settings.azure_speech_key)
        if stt is None or tts is None or azure_key is None:
            print("Audio mode skipped: needs AZURE_SPEECH_KEY (caller voice + STT + TTS).")
            if args.mode == "audio":
                return 2
        else:
            from lahja.tts.azure import AzureTTS

            caller = CallerVoice(
                AzureTTS(key=azure_key, region=settings.azure_speech_region,
                         voice=CALLER_VOICE, sample_rate=16_000),
                CALLER_VOICE,
            )  # fmt: skip
            subset = [s for s in scenarios if s.audio]
            print(f"Audio mode: {len(subset)} scenarios")
            audio = await _run_all(
                subset, lambda s: run_audio(s, llm, stt, tts, caller), args.audio_concurrency
            )
            await tts.aclose()

    meta = {
        "started": started,
        "duration_s": time.perf_counter() - clock,
        "model": settings.llm_label,
        "effort": settings.llm_effort if settings.llm_provider == "anthropic" else "n/a",
        "stt": settings.stt_provider if audio else "-",
        "tts": settings.tts_provider if audio else "-",
    }
    report = build_report(text, audio, meta)
    write_report(report, args.out)
    if args.out == REPORT_DIR and args.mode == "all" and not (args.only or args.category):
        update_readme(report, README)
    for mode, summary in (("text", report["text"]), ("audio", report["audio"])):
        if summary:
            rate, count = summary["success_rate"], summary["scenarios"]
            print(f"{mode}: success {rate:.1%} over {count} scenarios")
    print(f"Report: {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
