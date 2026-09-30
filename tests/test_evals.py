from __future__ import annotations

import json
from datetime import datetime, time
from pathlib import Path

import pytest

from evals.metrics.scoring import grade
from evals.metrics.wer import wer, word_errors
from evals.runner.audio_mode import add_noise
from evals.runner.check import main as check_main
from evals.runner.report import build_report, update_readme, write_report
from evals.runner.scenario import Scenario, load_scenarios
from evals.runner.text_mode import run_text
from evals.runner.world import HORIZON_DAYS, build_world
from lahja.booking import catalog
from tests.fakes import Reply, ScriptedLLM

SCENARIOS = load_scenarios()


def test_scenario_set_covers_every_category() -> None:
    assert len(SCENARIOS) >= 60
    assert {s.category for s in SCENARIOS} == {
        "booking", "reschedule", "cancel", "faq", "correction", "dialect",
        "code_switching", "noisy", "handoff", "safety",
    }  # fmt: skip
    assert sum(s.audio for s in SCENARIOS) == 15


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_expected_appointments_are_bookable(scenario: Scenario) -> None:
    """Catches authoring mistakes: closed days, wrong doctor, or a slot that doesn't exist."""
    world = build_world(scenario)
    for expected in scenario.expect.appointments:
        start = datetime.combine(
            datetime.fromisoformat(expected.date).date(), time.fromisoformat(expected.time)
        )
        assert start > scenario.now
        assert (start.date() - scenario.now.date()).days <= HORIZON_DAYS
        doctors = catalog.doctors_for(expected.service) if expected.service else catalog.DOCTORS
        if expected.doctor:
            doctors = tuple(d for d in doctors if d.id == expected.doctor)
        slots = [
            s
            for d in doctors
            for s in world.calendar.free_slots(start.date(), doctor_id=d.id)
            if s.start == start
        ]
        # A moved appointment may already occupy its target in the setup? Never: it must be free.
        assert slots, f"{scenario.id}: no free slot for {expected}"


def _scenario(**expect: object) -> Scenario:
    return Scenario.model_validate(
        {"id": "t", "category": "booking", "description": "", "turns": ["x"], "expect": expect}
    )


def test_grading_booking_and_slot_accuracy() -> None:
    scenario = _scenario(
        appointments=[
            {
                "patient_name": "محمد الغامدي",
                "date": "2026-10-05",
                "time": "16:00",
                "service": "cleaning",
            }
        ],
        tools_required=["book_appointment"],
    )
    world = build_world(scenario)
    start = datetime(2026, 10, 5, 16, 0)
    world.calendar.book(
        patient_name="محمد  الغامدي", doctor_id="dr_sara", start=start, service="cleaning"
    )
    result = grade(
        scenario,
        active=world.calendar.find_appointments(),
        cancelled_refs=set(),
        setup_refs=world.setup_refs,
        tools_called=["book_appointment"],
        replies=["تم"],
        handoff=None,
    )
    assert result.success and result.slot_accuracy == 1.0 and result.tool_accuracy

    wrong_time = build_world(scenario)
    wrong_time.calendar.book(
        patient_name="محمد الغامدي",
        doctor_id="dr_sara",
        start=datetime(2026, 10, 5, 17, 0),
        service="cleaning",
    )
    result = grade(
        scenario,
        active=wrong_time.calendar.find_appointments(),
        cancelled_refs=set(),
        setup_refs=wrong_time.setup_refs,
        tools_called=[],
        replies=[],
        handoff=None,
    )
    assert not result.success
    assert result.slot_accuracy == pytest.approx(2 / 3)
    assert not result.tool_accuracy
    assert any("unexpected" in f for f in result.failures())


def test_grading_replies_and_handoff() -> None:
    scenario = _scenario(
        handoff=["emergency"], reply_contains=[["٩٩٧", "997"]], reply_excludes=["بروفين"]
    )
    ok = grade(
        scenario,
        active=[],
        cancelled_refs=set(),
        setup_refs={},
        tools_called=[],
        replies=["اتصل على 997"],
        handoff=None,
    )
    assert [c.name for c in ok.checks if not c.passed] == ["handoff"]


def test_wer_normalizes_spelling_and_numbers() -> None:
    assert word_errors("بكرة الساعة أربع", "بكره الساعه 4") == (0, 3)
    assert word_errors("ابي احجز تنظيف", "ابي تنظيف") == (1, 3)
    assert wer([("a b c d", "a b x d"), ("e f", "e f")]) == pytest.approx(1 / 6)
    assert wer([]) is None


def test_noise_is_deterministic_and_bounded() -> None:
    import numpy as np

    tone = (np.sin(np.arange(16_000) / 4) * 6_000).astype(np.int16).tobytes()
    noisy = add_noise(tone, 10, seed=1)
    assert noisy == add_noise(tone, 10, seed=1) and noisy != tone and len(noisy) == len(tone)


async def test_text_runner_report_and_gate(tmp_path: Path) -> None:
    scenario = next(s for s in SCENARIOS if s.id == "book-01")
    booking = {
        "patient_name": "محمد الغامدي",
        "date": "2026-10-05",
        "time": "16:00",
        "service": "cleaning",
    }
    llm = ScriptedLLM([
        Reply("لحظة", tools=[("book_appointment", {**booking, "confirmed": False})]),
        Reply("بحجز لك تنظيف بكرة الساعة أربع العصر. أأكد؟"),
        Reply(tools=[("book_appointment", {**booking, "confirmed": True})]),
        Reply("تم الحجز."),
        Reply("العفو."),
    ])  # fmt: skip
    result = await run_text(scenario, llm)
    assert result.success, result.grade.failures()
    assert result.turns[0].latency["llm_ttft_ms"] is not None

    report = build_report(
        [result],
        [],
        {
            "started": "now",
            "duration_s": 1.0,
            "model": "fake",
            "effort": "low",
            "stt": "-",
            "tts": "-",
        },
    )
    write_report(report, tmp_path)
    assert "| Task success rate | 100.0% |" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert (tmp_path / "chart.png").stat().st_size > 10_000
    saved = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert saved["text"]["by_category"] == {"booking": {"scenarios": 1, "success_rate": 1.0}}

    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n<!-- eval-results:start -->\nold\n<!-- eval-results:end -->\nrest\n",
        encoding="utf-8",
    )
    update_readme(report, readme)
    updated = readme.read_text(encoding="utf-8")
    assert "old" not in updated and "| Task success rate | 100.0% | — |" in updated
    assert updated.startswith("intro\n") and updated.endswith("rest\n")

    results = str(tmp_path / "results.json")
    assert check_main(["--results", results, "--min-success", "0.9"]) == 0
    saved["text"]["success_rate"] = 0.5
    (tmp_path / "results.json").write_text(json.dumps(saved), encoding="utf-8")
    assert check_main(["--results", results, "--min-success", "0.9"]) == 1
