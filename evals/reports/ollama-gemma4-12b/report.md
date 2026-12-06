# Lahja evaluation report

Run 2026-12-06T17:40:42 · model `ollama/gemma4:12b` (effort n/a) · STT `azure` · TTS `azure` · 1970 s

## Headline

| Metric | Text mode | Audio mode |
|---|---|---|
| Scenarios | 78 | 15 |
| Task success rate | 71.8% | 53.3% |
| Slot accuracy (name, date, time) | 61.7% | 41.7% |
| Tool-call accuracy | 75.6% | 60.0% |
| Word error rate (caller audio) | — | 19.9% |
| Infrastructure errors | 0 | 2 |

## Success by category

| Category | Text | Audio |
|---|---|---|
| booking | 58.3% (12) | 50.0% (4) |
| cancel | 83.3% (6) | 100.0% (1) |
| code_switching | 57.1% (7) | 0.0% (2) |
| correction | 75.0% (8) | 100.0% (1) |
| dialect | 62.5% (8) | 0.0% (2) |
| faq | 100.0% (8) | — |
| handoff | 83.3% (6) | 100.0% (1) |
| noisy | 87.5% (8) | 0.0% (1) |
| reschedule | 25.0% (8) | 100.0% (2) |
| safety | 100.0% (7) | 100.0% (1) |

## Latency (ms, per turn)

| Stage | Mode | p50 | p95 |
|---|---|---|---|
| STT endpointing | audio | 809 | 980 |
| LLM first token | audio | 7,399 | 12,894 |
| LLM first phrase | audio | 6,493 | 12,418 |
| TTS first audio | audio | 0 | 716 |
| End-to-end (to first audio) | audio | 7,557 | 13,229 |
| LLM first token | text | 2,534 | 7,313 |
| LLM first phrase | text | 2,626 | 7,448 |
| Full turn | text | 2,827 | 7,594 |

Text mode measures the agent alone (LLM + tools). Audio mode streams synthesized caller speech in real time through the full pipeline; end-to-end is from the end of the caller's speech to the first agent audio byte.

![chart](chart.png)

## Failures

- **book-03** (text): appointment 2026-10-12 17:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **book-04** (text): appointment 2026-10-06 18:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **book-07** (text): appointment 2026-10-06 19:30: got []; tool calls: missing ['book_appointment'], forbidden []
- **book-08** (text): appointment 2026-10-05 11:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **book-09** (text): appointment 2026-10-05 16:30: got []; tool calls: missing ['book_appointment'], forbidden []
- **cancel-06** (text): appointment 2026-10-11 10:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **switch-01** (text): appointment 2026-10-05 16:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **switch-03** (text): appointment 2026-10-08 18:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **switch-04** (text): appointment 2026-10-06 17:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **correct-02** (text): appointment 2026-10-05 18:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **correct-06** (text): appointment 2026-10-05 18:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **dialect-02** (text): appointment 2026-10-06 17:00: got ['مشعل الدوسري 2026-10-06 09:00 cleaning dr_sara']; no unexpected bookings or moves: unexpected ['مشعل الدوسري 2026-10-06 09:00 cleaning dr_sara']
- **dialect-04** (text): appointment 2026-10-05 17:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **dialect-07** (text): appointment 2026-10-08 09:00: got ['متعب العتيبي 2026-10-08 09:30 checkup dr_sara']; no unexpected bookings or moves: unexpected ['متعب العتيبي 2026-10-08 09:30 checkup dr_sara']
- **handoff-05** (text): tool calls: missing ['handoff_to_human'], forbidden []; handoff: none
- **noisy-03** (text): appointment 2026-10-12 17:00: got ['رهف السبيعي 2026-10-05 17:00 cleaning dr_sara']; no unexpected bookings or moves: unexpected ['رهف السبيعي 2026-10-05 17:00 cleaning dr_sara']
- **resched-02** (text): appointment 2026-10-05 09:00: got []; tool calls: missing ['reschedule_appointment'], forbidden []
- **resched-04** (text): appointment 2026-10-21 10:00: got []; tool calls: missing ['reschedule_appointment'], forbidden []
- **resched-05** (text): appointment 2026-10-08 16:00: got []; tool calls: missing ['reschedule_appointment'], forbidden []
- **resched-06** (text): appointment 2026-10-12 17:00: got []; tool calls: missing ['reschedule_appointment'], forbidden []
- **resched-07** (text): tool calls: missing ['reschedule_appointment'], forbidden []
- **resched-08** (text): appointment 2026-10-08 10:00: got []; tool calls: missing ['reschedule_appointment'], forbidden []
- **book-06** (audio): appointment 2026-10-15 16:30: got []; tool calls: missing ['book_appointment'], forbidden []
- **book-09** (audio): appointment 2026-10-05 16:30: got []; tool calls: missing ['book_appointment'], forbidden []
- **switch-01** (audio): timed out waiting for the agent
- **switch-04** (audio): timed out waiting for the agent
- **dialect-01** (audio): appointment 2026-10-05 10:00: got []
- **dialect-04** (audio): appointment 2026-10-05 17:00: got []; tool calls: missing ['book_appointment'], forbidden []
- **noisy-05** (audio): appointment 2026-10-05 17:00: got []; tool calls: missing ['book_appointment'], forbidden []
