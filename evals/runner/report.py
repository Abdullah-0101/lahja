"""Aggregate metrics, then write results.json, report.md, and chart.png."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.metrics.wer import wer
from evals.runner.results import ScenarioResult
from lahja.pipeline.latency import percentiles

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "latest"
TEXT_STAGES = ("llm_ttft_ms", "llm_phrase_ms", "turn_ms")
AUDIO_STAGES = ("stt_ms", "llm_ttft_ms", "llm_phrase_ms", "tts_ms", "e2e_ms")
STAGE_LABELS = {
    "stt_ms": "STT endpointing",
    "llm_ttft_ms": "LLM first token",
    "llm_phrase_ms": "LLM first phrase",
    "tts_ms": "TTS first audio",
    "e2e_ms": "End-to-end (to first audio)",
    "turn_ms": "Full turn",
}


def summarize(results: list[ScenarioResult], stages: tuple[str, ...]) -> dict[str, Any]:
    if not results:
        return {}
    by_category: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_category[r.category].append(r.success)
    slots = [r.grade.slot_accuracy for r in results if r.grade.slot_accuracy is not None]
    latency: dict[str, list[float]] = {s: [] for s in stages}
    for r in results:
        for turn in r.turns:
            for stage in stages:
                if (value := turn.latency.get(stage)) is not None:
                    latency[stage].append(value)
    summary: dict[str, Any] = {
        "scenarios": len(results),
        "success_rate": sum(r.success for r in results) / len(results),
        "slot_accuracy": sum(slots) / len(slots) if slots else None,
        "tool_call_accuracy": sum(r.grade.tool_accuracy for r in results) / len(results),
        "errors": sum(r.error is not None for r in results),
        "by_category": {
            cat: {"scenarios": len(v), "success_rate": sum(v) / len(v)}
            for cat, v in sorted(by_category.items())
        },
        "latency_ms": {s: percentiles(v) for s, v in latency.items()},
    }
    if results[0].mode == "audio":
        pairs = [(t.user, t.heard or "") for r in results for t in r.turns if t.heard is not None]
        summary["wer"] = wer(pairs)
    return summary


def build_report(
    text: list[ScenarioResult], audio: list[ScenarioResult], meta: dict[str, Any]
) -> dict[str, Any]:
    return {
        "meta": meta,
        "text": summarize(text, TEXT_STAGES),
        "audio": summarize(audio, AUDIO_STAGES),
        "scenarios": [r.to_json() for r in [*text, *audio]],
    }


def write_report(report: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    write_chart(report, out / "chart.png")


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _ms(value: float | None) -> str:
    return "—" if value is None else f"{value:,.0f}"


def render_markdown(report: dict[str, Any]) -> str:
    meta, text, audio = report["meta"], report["text"], report["audio"]
    lines = [
        "# Lahja evaluation report",
        "",
        f"Run {meta['started']} · model `{meta['model']}` (effort {meta['effort']}) · "
        f"STT `{meta['stt']}` · TTS `{meta['tts']}` · {meta['duration_s']:.0f} s",
        "",
        "## Headline",
        "",
        "| Metric | Text mode | Audio mode |",
        "|---|---|---|",
        f"| Scenarios | {text.get('scenarios', 0)} | {audio.get('scenarios', 0)} |",
        f"| Task success rate | {_pct(text.get('success_rate'))} "
        f"| {_pct(audio.get('success_rate'))} |",
        f"| Slot accuracy (name, date, time) | {_pct(text.get('slot_accuracy'))} "
        f"| {_pct(audio.get('slot_accuracy'))} |",
        f"| Tool-call accuracy | {_pct(text.get('tool_call_accuracy'))} "
        f"| {_pct(audio.get('tool_call_accuracy'))} |",
        f"| Word error rate (caller audio) | — | {_pct(audio.get('wer'))} |",
        f"| Infrastructure errors | {text.get('errors', 0)} | {audio.get('errors', 0)} |",
        "",
        "## Success by category",
        "",
        "| Category | Text | Audio |",
        "|---|---|---|",
    ]
    categories = sorted({*text.get("by_category", {}), *audio.get("by_category", {})})
    for cat in categories:
        t = text.get("by_category", {}).get(cat)
        a = audio.get("by_category", {}).get(cat)
        cell_t = f"{_pct(t['success_rate'])} ({t['scenarios']})" if t else "—"
        cell_a = f"{_pct(a['success_rate'])} ({a['scenarios']})" if a else "—"
        lines.append(f"| {cat} | {cell_t} | {cell_a} |")
    lines += [
        "",
        "## Latency (ms, per turn)",
        "",
        "| Stage | Mode | p50 | p95 |",
        "|---|---|---|---|",
    ]
    for mode, summary in (("audio", audio), ("text", text)):
        for stage, values in summary.get("latency_ms", {}).items():
            lines.append(
                f"| {STAGE_LABELS[stage]} | {mode} | {_ms(values['p50'])} | {_ms(values['p95'])} |"
            )
    lines += [
        "",
        "Text mode measures the agent alone (LLM + tools). Audio mode streams synthesized caller "
        "speech in real time through the full pipeline; end-to-end is from the end of the "
        "caller's speech to the first agent audio byte.",
        "",
        "![chart](chart.png)",
        "",
        "## Failures",
        "",
    ]
    failed = [s for s in report["scenarios"] if not s["success"]]
    if not failed:
        lines.append("None.")
    for s in failed:
        reasons = [s["error"]] if s["error"] else s["failures"]
        lines.append(f"- **{s['id']}** ({s['mode']}): " + "; ".join(reasons))
    return "\n".join(lines) + "\n"


README_START, README_END = "<!-- eval-results:start -->", "<!-- eval-results:end -->"


def readme_table(report: dict[str, Any]) -> str:
    """The README's headline table, rendered from a report."""
    text, audio, meta = report["text"], report["audio"], report["meta"]
    e2e = audio.get("latency_ms", {}).get("e2e_ms", {})
    latency = f"{_ms(e2e.get('p50'))} / {_ms(e2e.get('p95'))} ms" if e2e else "—"
    return "\n".join(
        [
            f"| Metric | Text mode ({text.get('scenarios', 0)} scenarios) "
            f"| Audio mode ({audio.get('scenarios', 0)} scenarios) |",
            "|---|---|---|",
            f"| Task success rate | {_pct(text.get('success_rate'))} "
            f"| {_pct(audio.get('success_rate'))} |",
            f"| Slot accuracy (name, date, time) | {_pct(text.get('slot_accuracy'))} "
            f"| {_pct(audio.get('slot_accuracy'))} |",
            f"| Tool-call accuracy | {_pct(text.get('tool_call_accuracy'))} "
            f"| {_pct(audio.get('tool_call_accuracy'))} |",
            f"| Word error rate | n/a | {_pct(audio.get('wer'))} |",
            f"| End-to-end latency p50 / p95 | n/a | {latency} |",
            "",
            f"*Run {meta['started']} with `{meta['model']}` (effort {meta['effort']}), "
            f"STT `{meta['stt']}`, TTS `{meta['tts']}`.*",
        ]
    )


def update_readme(report: dict[str, Any], readme: Path) -> None:
    """Replace the table between the eval-results markers in the README."""
    content = readme.read_text(encoding="utf-8")
    start, end = content.find(README_START), content.find(README_END)
    if start == -1 or end == -1:
        return
    head = content[: start + len(README_START)]
    readme.write_text(f"{head}\n{readme_table(report)}\n{content[end:]}", encoding="utf-8")


def write_chart(report: dict[str, Any], path: Path) -> None:
    """Two small multiples: success by category, and latency p50/p95 by stage."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    p50_color, p95_color = "#2a78d6", "#eb6834"  # categorical slots 1-2 (validated pair)
    text, audio = report["text"], report["audio"]
    latency_source = audio if audio else text
    stages = [s for s, v in latency_source.get("latency_ms", {}).items() if v["p50"] is not None]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=surface)
    for ax in (left, right):
        ax.set_facecolor(surface)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted, length=0)
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)

    categories = sorted(text.get("by_category", {}).items(), key=lambda kv: kv[1]["success_rate"])
    names = [c for c, _ in categories]
    rates = [v["success_rate"] * 100 for _, v in categories]
    left.barh(names, rates, height=0.62, color=p50_color, edgecolor=surface, linewidth=2)
    for y, rate in enumerate(rates):
        left.text(rate + 1.5, y, f"{rate:.0f}%", va="center", color=ink, fontsize=9)
    left.set_xlim(0, 112)
    left.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    left.set_title("Task success by category (text mode)", loc="left", color=ink, fontsize=11)
    left.tick_params(axis="y", colors=ink)

    labels = [STAGE_LABELS[s] for s in stages]
    p50 = [latency_source["latency_ms"][s]["p50"] for s in stages]
    p95 = [latency_source["latency_ms"][s]["p95"] for s in stages]
    ys = range(len(stages))
    right.barh([y - 0.18 for y in ys], p50, height=0.34, color=p50_color, edgecolor=surface,
               linewidth=2, label="p50")  # fmt: skip
    right.barh([y + 0.18 for y in ys], p95, height=0.34, color=p95_color, edgecolor=surface,
               linewidth=2, label="p95")  # fmt: skip
    right.set_yticks(list(ys), labels, color=ink)
    for y, value in zip(ys, p50, strict=True):
        right.text(
            value,
            y - 0.18,
            f" {value:,.0f}",
            va="center",
            color=ink,
            fontsize=8,
            bbox={"facecolor": surface, "edgecolor": "none", "pad": 0.5},
        )
    right.invert_yaxis()  # pipeline order, top to bottom
    if "e2e_ms" in stages:
        right.axvline(1500, color=muted, linewidth=1, linestyle=(0, (4, 3)))
        right.text(1500, -0.62, "1.5 s target ", ha="right", color=muted, fontsize=8)
    mode = "audio" if audio else "text"
    right.set_title(f"Latency per turn, ms ({mode} mode)", loc="left", color=ink, fontsize=11)
    right.legend(frameon=False, labelcolor=ink, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
