<p align="center">
  <img src="web/logo.svg" width="88" alt="Lahja logo: a speech bubble whose sound bars form a smile">
</p>

<h1 align="center">Lahja · لهجة</h1>

<p align="center">
  <b>A real-time voice receptionist that books dental appointments in Saudi Arabic.</b><br>
  It understands the dialect, reads every booking back before saving it, and knows when to hand the call to a person.
</p>

<p align="center">
  <a href="https://github.com/Abdullah-0101/lahja/actions/workflows/ci.yml"><img src="https://github.com/Abdullah-0101/lahja/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11-0b4d3b" alt="Python 3.11">
  <img src="https://img.shields.io/badge/LLM-Claude%20%7C%20Ollama-0b4d3b" alt="LLM: Claude or Ollama">
  <img src="https://img.shields.io/badge/speech-Azure%20ar--SA-0b4d3b" alt="Speech: Azure ar-SA">
  <img src="https://img.shields.io/badge/evals-78%20scenarios-c99a5b" alt="78 eval scenarios">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0b4d3b" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/demo-script.md">Demo script</a>
</p>

<p align="center">
  <img src="docs/images/site-desktop.png" width="74%" alt="Lahja's website: the pitch on the right and the live call console with a sample call on the left">
  &nbsp;
  <img src="docs/images/site-mobile.png" width="21%" alt="The same page on a phone">
</p>

## What it does

Callers talk to Lahja in the browser the way they would talk to a receptionist in Riyadh or Jeddah. It books, reschedules and cancels through tool calls against a real calendar, answers clinic questions, and starts speaking before the model has finished its reply.

| | The caller says | What Lahja does |
|---|---|---|
| **Book, move, cancel** | «أبي أقدّم موعدي لبكرة نفس الوقت» | Checks the clinic calendar and offers the nearest free slots when the one asked for is taken |
| **Saudi dialects** | «باچر» · «عقب بكرة» · «الثلوث» | Najdi, Hijazi, Southern and Gulf words, plus English mixed in; dates, times and Hijri dates are resolved in code, not guessed by the model |
| **Read back, then book** | «تنظيف مع دكتورة سارة، الاثنين أربع ونص العصر. أأكد؟» | Two-phase tools: nothing is written until the caller agrees to the exact readback |
| **Interrupt any time** | «لا، الخميس مو الأربعاء» | Stops talking within one audio frame, knows what the caller actually heard, and changes only what was corrected |
| **Hand off to a person** | «أبي أكلم موظف» | Builds a structured summary (reason, intent, name, pending request) a human can act on in five seconds |
| **Emergencies** | «عندي نزيف من ساعة وما وقف» | Skips the model, gives the 997 instructions straight away and opens an urgent handoff; no diagnoses or medication advice |

All clinic data is synthetic: «عيادات مكة» (Makkah Clinics), its doctors and its appointments are made up.

## How it works

```mermaid
flowchart LR
    Mic[Browser mic<br/>16 kHz PCM] -->|WebSocket| STT[Streaming STT<br/>Azure ar-SA · Deepgram · faster-whisper]
    STT -->|partials| Barge{Barge-in}
    STT -->|final + confidence| Norm[Arabic normalization<br/>dates · times · Hijri · numbers]
    Norm -->|text + context hints| Agent[Agent<br/>Claude or Ollama + tool loop]
    Agent <--> Tools[Tools<br/>two-phase book / reschedule / cancel]
    Tools <--> Cal[(Calendar<br/>SQLite)]
    Agent -->|text deltas| Chunk[Phrase chunker] --> TTS[Streaming TTS<br/>Azure · ElevenLabs]
    TTS -->|PCM| Player[Browser player<br/>flushable queue]
    Barge -->|cancel turn + clear audio| Player
    Agent -.-> Handoff[Handoff summary<br/>+ emergency fast path]
```

| Piece | What it does |
|---|---|
| **Streaming pipeline** | Mic frames → STT partials and finals → agent → phrase chunker → TTS chunks → a ring-buffer player. The first phrase goes to TTS as soon as it forms a clause. When the model calls a tool first, a cached filler («لحظة أشيك لك») plays. |
| **Two-phase tools** | `book/reschedule/cancel(confirmed=false)` returns a deterministic Saudi-Arabic readback. Nothing is written until a `confirmed=true` call matches it exactly, so "read back and confirm" is enforced in code. |
| **Normalization** | Arabic-Indic digits; spoken numbers (`خمسطعش`, `اثنعش`); بكرة / عقب بكرة / باچر; `الثلوث` and `الربوع`; Sunday-start weeks; Hijri via Umm al-Qura; `أربع ونص العصر` and `خمس إلا ربع`; negation for corrections («مو الأربعاء»). Results reach the model as hints next to the caller's words, which are never rewritten. |
| **Handoff and safety** | Signals for "I want a person", frustration and repeated low-confidence audio. Emergencies (bleeding that won't stop, airway swelling, facial trauma) get a fixed 997 escalation without waiting for the model. |
| **Provider-agnostic** | `STTProvider`, `LLMClient` and `TTSProvider` base classes with config-selected implementations. The calendar sits behind a `CalendarBackend` protocol, ready for Google Calendar. |

More detail: [docs/architecture.md](docs/architecture.md) · [docs/evaluation.md](docs/evaluation.md) · [docs/demo-script.md](docs/demo-script.md)

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and `make` (on Windows: `winget install ezwinports.make`). uv installs Python 3.11 for you.

```bash
cp .env.example .env
```

Then pick the model:

| | Claude (best quality) | Ollama (free, runs on your GPU) |
|---|---|---|
| **In `.env`** | `ANTHROPIC_API_KEY=sk-ant-...` | `LLM_PROVIDER=ollama` |
| **Setup** | An Anthropic API key with credit | [Ollama](https://ollama.com) and `ollama pull gemma4:12b` (about 8 GB) |
| **Trade-off** | Fast, follows the booking rules closely | Free and offline, but slower and weaker in dialect (see [Evaluation](#evaluation)) |

For voice in and out, also add `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION` (the free F0 tier is enough to try it). Without them the page runs in text mode.

```bash
make dev
```

Open <http://localhost:8000> in Chrome or Edge, press the mic and talk. Headphones make interrupting it more reliable.

| Command | What it does |
|---|---|
| `make dev` | Install dependencies and run the server with auto-reload |
| `make test` | Unit tests (offline, no keys needed) |
| `make lint` | Ruff lint, format check, and mypy (strict) |
| `make chat` | Chat with the agent in the terminal, text only |
| `make eval` | Full evaluation → `evals/reports/latest/{report.md,results.json,chart.png}` |
| `make eval-check` | Regression gate: fails below `MIN_SUCCESS` (default 0.85) |
| `make up` | Run in Docker (`docker compose up --build`) |

## Evaluation

78 scripted calls across 10 categories: booking, rescheduling, cancelling, FAQs, corrections, dialects (Najdi, Hijazi, Southern, Gulf), code-switching, noisy and ambiguous input, handoff triggers and safety. 15 of them also run in audio mode, with synthesized caller speech streamed through the real pipeline. Grading is deterministic (the calendar's final state, tool calls, handoff reason and reply checks), with no LLM judge, so results are reproducible and cheap.

**Claude** (`make eval` refreshes this table):

<!-- eval-results:start -->
| Metric | Text mode (78 scenarios) | Audio mode (15 scenarios) |
|---|---|---|
| Task success rate | — | — |
| Slot accuracy (name, date, time) | — | — |
| Tool-call accuracy | — | — |
| Word error rate | n/a | — |
| End-to-end latency p50 / p95 | n/a | — |

*Not run yet in this checkout: `make eval` needs `ANTHROPIC_API_KEY` (and `AZURE_SPEECH_KEY` for audio mode).*
<!-- eval-results:end -->

**Local model**, `gemma4:12b` through Ollama on an RTX 5070 with thinking on ([full report](evals/reports/ollama-gemma4-12b/report.md)):

| Metric | Text mode (78) | Audio mode (15) |
|---|---|---|
| Task success rate | 71.8% | 53.3% |
| Slot accuracy (name, date, time) | 61.7% | 41.7% |
| Tool-call accuracy | 75.6% | 60.0% |
| Word error rate | n/a | 19.9% |
| Time to first reply, p50 / p95 | 2.8 s / 7.6 s | 7.6 s / 13.2 s |

FAQ and safety scenarios pass 100% on the local model. Most failures are bookings that stall after checking availability, and reschedules by booking number (25%).

## Configuration

All settings live in `.env`; see [.env.example](.env.example).

| Variable | Default | Notes |
|---|---|---|
| `STT_PROVIDER` | `azure` | `azure`, `deepgram`, or `whisper` (local; `uv sync --extra whisper`) |
| `TTS_PROVIDER` | `azure` | `azure` or `elevenlabs` |
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `ollama` (a local model: free, offline, weaker in Saudi dialect) |
| `LLM_MODEL` / `LLM_EFFORT` | `claude-opus-5-5` / `low` | Low effort keeps time-to-first-token small for voice |
| `OLLAMA_MODEL` / `OLLAMA_NUM_CTX` | `gemma4:12b` / `16384` | Any Ollama model with tool calling; run `ollama pull <model>` first |
| `OLLAMA_THINK` | `true` | Off is about 3 s faster per reply, but small models then skip the booking rules |
| `AZURE_TTS_VOICE` | `ar-SA-HamedNeural` | Any Azure `ar-SA` neural voice |
| `AZURE_STT_LANGUAGES` | `ar-SA` | e.g. `ar-SA,en-US` for continuous language identification |
| `AZURE_SEGMENTATION_SILENCE_MS` | `500` | How long a pause ends a turn |
| `BARGE_IN_MIN_CHARS` | `2` | Minimum partial transcript length that interrupts the agent |
| `LAHJA_TODAY` | *(unset)* | Pin "today" for repeatable demos |

## Project layout

```
src/lahja/   api · pipeline · stt · llm · tts · tools · booking · normalization · handoff · config
web/         index.html, app.js, style.css, logo.svg, AudioWorklets for capture and playback
evals/       scenarios/*.jsonl · runner · metrics · reports
tests/       220 offline tests (fake LLM, STT and TTS; mocked Ollama; in-memory calendar)
docs/        architecture · evaluation · demo script · images
```

## Known limitations

- **Latency depends on the model.** Claude Opus 5.5 always thinks; `effort: low` keeps it short. A local 12B model needs its thinking on to follow the booking rules, which puts replies at about 3 s in text and 7.6 s end to end by voice.
- **Barge-in relies on echo cancellation.** Without headphones, loud speakers can leak the agent's own voice into the mic and trigger a false interruption. `BARGE_IN_MIN_CHARS` trades sensitivity for robustness.
- **Code-switching inside a sentence** depends on the `ar-SA` recognizer, which often writes English words in Arabic script. The model copes, but recognition of English names is weaker.
- **Scheduling is simplified.** One 30-minute slot per appointment, a single clinic, and no patient identity check beyond name plus booking number.
- **The evals use synthetic speech.** Real callers bring accents, background noise and overlapping speech that TTS-generated audio doesn't fully represent.
- **Synthetic data only.** No real patient data is stored; transcripts live in memory for the duration of a call.

## Roadmap

- **Phone calls:** a Twilio Media Streams adapter (μ-law 8 kHz ↔ PCM16) that plugs into the same `VoiceSession`.
- **Google Calendar and clinic PMS backends** behind `CalendarBackend`.
- **More verticals:** the tools and normalization layer carry over to other appointment businesses (clinics, salons, car service); they differ mainly in catalog and prompt.
- **Confirmations by SMS or WhatsApp** after booking, with a reschedule link.
- **Evaluation:** recorded human speech, LLM-judged tone and politeness, and latency tracking over time in CI.
- **Speculative LLM start** on stable partial transcripts, to trim endpointing latency further.

## License

[MIT](LICENSE) © 2026 Abdullah Alsalem. The clinic, doctors and appointments in this repository are synthetic.
