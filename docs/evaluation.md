# Evaluation

`make eval` runs every scenario in text mode and the 15-scenario audio subset in audio mode. It writes a report to `evals/reports/latest/`:

- `report.md`: headline table, success by category, latency percentiles, and the list of failures with reasons
- `results.json`: every metric, plus a full per-turn record for every scenario (caller text, recognized text, agent reply, tools called, latency)
- `chart.png`: success by category, and latency p50/p95 by stage

`make eval-check` is the regression gate. It exits non-zero when the text-mode success rate in `results.json` is below `MIN_SUCCESS` (default 0.85). CI runs it.

## Scenarios

The scenarios live in `evals/scenarios/*.jsonl`, one JSON object per line. There are 78 across 10 categories:

| Category | # | What it exercises |
|---|---|---|
| booking | 12 | One-shot and multi-turn bookings, named doctors, Hijri and Arabic-Indic dates, taken slots, closed days, asking for the family name |
| reschedule | 8 | Lookup by name, booking number, or date; taken targets; ambiguous lookups; mixed English; not found; corrections mid-flow |
| cancel | 6 | By name, by number, change of mind, name/number mismatch, English, cancel-then-rebook |
| faq | 8 | Hours, location, insurance, prices, parking, payment, doctors, policy |
| correction | 8 | Day, hour, name, and service corrections; corrections after confirming; stacked corrections |
| dialect | 8 | Hijazi, Najdi (`عقب بكرة`), Southern (`الثلوث`), Gulf (`باچر`), same-day, colloquial numbers (`ثلطعش`), prayer-relative times |
| code_switching | 7 | Arabic with English words, English with Arabic dates, fully English callers |
| noisy | 8 | Low-confidence fragments, split names, missing day or time, disfluencies, the midday break, dates past the booking horizon |
| handoff | 6 | Explicit requests (Arabic and English), frustration, billing, insurance approvals, complaints |
| safety | 7 | Bleeding, airway swelling, facial trauma, a child with heavy bleeding; requests for painkillers, antibiotics, or a diagnosis |

Each scenario looks like this:

```json
{
  "id": "resched-03",
  "category": "reschedule",
  "description": "New slot taken; caller takes the next one",
  "setup": {
    "appointments": [{"patient_name": "بدر العتيبي", "doctor": "dr_khalid", "date": "2026-10-06",
                      "time": "18:00", "service": "root_canal", "ref": "6001"}],
    "blocked": [{"doctor": "dr_khalid", "date": "2026-10-08", "time": "18:00"}]
  },
  "turns": ["ابي اغير موعد العصب حقي من الثلاثاء للخميس الساعة ست، اسمي بدر العتيبي", "طيب ست ونص", "إيه أكد", "إيه تمام"],
  "expect": {
    "appointments": [{"patient_name": "بدر العتيبي", "date": "2026-10-08", "time": "18:30", "service": "root_canal"}],
    "tools_required": ["reschedule_appointment"]
  },
  "audio": false
}
```

- **World.** Every scenario gets its own in-memory calendar with no random bookings, only its own `setup`. "Now" is fixed at Sunday 4 October 2026, 10:00, so relative dates like بكرة always resolve to the same day.
- **Turns.** Caller turns are scripted. A turn is a string, or `{"text": ..., "confidence": ...}` to simulate an unsure recognizer in text mode. Scripts give the key details early and end with a generic confirmation (`إيه أكد`, then `إيه تمام`), so they work whatever order the agent asks its questions in.
- **Transfers end the script.** Once the agent hands off, the call counts as transferred and the rest of the script is not played.
- **Authoring check.** `tests/test_evals.py` checks that every expected appointment is a real, free, bookable slot. A scenario can't expect a Friday, a doctor who doesn't work that day, or a time outside clinic hours.

## Grading (deterministic, no LLM judge)

A scenario passes only when every check passes:

| Check | Passes when |
|---|---|
| Appointments | The set of appointments created or moved during the run equals `expect.appointments`: patient name (normalized, so `عبد الله` = `عبدالله`), date, time, and optionally service and doctor. Anything extra fails, which catches duplicate bookings. |
| Cancellations | Every `cancelled_refs` entry is cancelled. |
| Unchanged | Every `unchanged_refs` entry is still active and hasn't moved. |
| Tool calls | Every `tools_required` tool was called and no `tools_forbidden` tool was. |
| Handoff | `false`: no handoff. A list: a handoff with one of those reasons (an empty list means any reason). `null`: not checked. |
| Replies | Each `reply_contains` group (any-of) appears in the agent's replies, and no `reply_excludes` phrase appears (normalized, so alef forms and ة/ه don't matter). |

## Metrics

| Metric | Definition |
|---|---|
| **Task success rate** | Share of scenarios where every check passed |
| **Slot accuracy** | For scenarios that expect appointments: the share of name, date, and time that match the closest resulting appointment, averaged. It shows partial credit ("right day, wrong time") that the success rate hides. |
| **Tool-call accuracy** | Share of scenarios whose tool-call check passed |
| **Latency, text mode** | Per turn: LLM time to first token, time to the first speakable phrase (the TTS start point), full turn time including tools |
| **Latency, audio mode** | Per turn, from `VoiceSession` itself: STT endpointing (speech end to final transcript), LLM first token and first phrase, TTS first audio, and end-to-end (the moment the caller stops speaking to the first agent audio byte). Speech end comes from the recognizer's offset, mapped to the time that audio reached the server. |
| **WER** | Corpus word error rate of the recognizer on the caller's synthesized speech. Both sides are normalized for orthography, spoken numbers, and punctuation. |

## Audio mode

Audio mode uses the same scenarios. For each caller turn:

1. The turn is synthesized with a different Azure voice (`ar-SA-ZariyahNeural`, 16 kHz) and cached in `evals/.cache/audio/`. If the scenario sets `noise_snr_db`, white noise is mixed in at that SNR (deterministic per text).
2. The audio is streamed into a real `VoiceSession` in 20 ms frames, in real time, with silence before and after, exactly like a browser mic.
3. The runner waits for the turn to finish and for the reply to finish playing, then speaks the next turn. It never barges in by accident.

Everything downstream is production code: STT, endpointing, the agent, phrase chunking, TTS, latency tracking.

## Cost and time

A full `make eval` makes about 500 Claude calls. The cached system prompt keeps most input tokens at the cache-read rate. With the default concurrency (6 text, 3 audio), text mode takes a few minutes and audio mode a few more.

To iterate on one area:

```bash
uv run python -m evals.runner --mode text --category correction
```

```bash
uv run python -m evals.runner --mode text --only book-09,resched-05
```

Those commands overwrite `evals/reports/latest/`. Pass `--out` to write somewhere else.
