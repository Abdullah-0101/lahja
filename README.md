# لهجة · Lahja

**A real-time voice agent that books dental appointments in Saudi Arabic.**

Callers talk to Lahja in the browser the way they'd talk to a receptionist in Riyadh or Jeddah: «أبي أحجز تنظيف بكرة العصر»، «لا، الخميس مو الأربعاء»، "can I get an appointment مع دكتورة سارة next week". Lahja books, reschedules, and cancels through tool calls against a real calendar, and answers clinic questions. It reads every booking back before committing and hands off to a human, with a structured summary, when it should. Every stage streams, so it starts speaking before the model has finished. You can interrupt it mid-sentence, and it knows exactly what you heard. It resolves Saudi date words, Hijri dates, and spoken times deterministically instead of trusting model arithmetic. And it ships with a 78-scenario evaluation suite that measures task success, slot accuracy, latency, and word error rate with one command.

**Demo:** the three-minute walkthrough is in [docs/demo-script.md](docs/demo-script.md). To add a GIF here, record it as described there, save it as `docs/demo.gif`, and add `![demo](docs/demo.gif)` to this line.

## Architecture

```mermaid
flowchart LR
    Mic[Browser mic<br/>16 kHz PCM] -->|WebSocket| STT[Streaming STT<br/>Azure ar-SA · Deepgram · faster-whisper]
    STT -->|partials| Barge{Barge-in}
    STT -->|final + confidence| Norm[Arabic normalization<br/>dates · times · Hijri · numbers]
    Norm -->|text + context hints| Agent[Agent<br/>Claude + tool loop]
    Agent <--> Tools[Tools<br/>two-phase book / reschedule / cancel]
    Tools <--> Cal[(Calendar<br/>SQLite)]
    Agent -->|text deltas| Chunk[Phrase chunker] --> TTS[Streaming TTS<br/>Azure · ElevenLabs]
    TTS -->|PCM| Player[Browser player<br/>flushable queue]
    Barge -->|cancel turn + clear audio| Player
    Agent -.-> Handoff[Handoff summary<br/>+ emergency fast path]
```

| Piece | What it does |
|---|---|
| **Streaming pipeline** | Mic frames → STT partials and finals → agent → phrase chunker → TTS chunks → a ring-buffer player. The first phrase goes to TTS as soon as it forms a clause. When the model calls a tool first, a cached filler («لحظة أشيك لك») plays. The prompt cache is pre-warmed while the greeting plays. |
| **Barge-in** | A partial transcript while the agent is speaking cancels the turn and flushes the browser's audio within one frame. The next turn tells the model which words the caller actually heard. |
| **Two-phase tools** | `book/reschedule/cancel(confirmed=false)` returns a deterministic Saudi-Arabic readback. Nothing is written until a `confirmed=true` call matches it exactly. The "read back and confirm" rule is enforced in code. |
| **Normalization** | Arabic-Indic digits; spoken numbers (`خمسطعش`, `اثنعش`); بكرة / عقب بكرة / باچر; `الثلوث` and `الربوع`; next week vs. this week (Sunday-start weeks); Hijri via Umm al-Qura; `أربع ونص العصر` and `خمس إلا ربع`; 12/24-hour; negation for corrections («مو الأربعاء»). Results go to the model as hints appended to the caller's words, which are never rewritten. |
| **Handoff and safety** | Signals for "I want a person", frustration, and repeated low-confidence audio. A structured `HandoffSummary` a human can act on in five seconds. Emergencies (bleeding that won't stop, airway swelling, facial trauma) skip the model and get a fixed 997 escalation. No diagnoses or medication advice. |
| **Provider-agnostic** | `STTProvider`, `LLMClient`, and `TTSProvider` base classes with config-selected implementations. The calendar sits behind a `CalendarBackend` protocol, ready for Google Calendar. |

Design details: [docs/architecture.md](docs/architecture.md) · Evaluation methodology: [docs/evaluation.md](docs/evaluation.md) · Demo walkthrough: [docs/demo-script.md](docs/demo-script.md)

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and `make`. uv installs Python 3.11 for you. On Windows, `winget install ezwinports.make`.

```bash
cp .env.example .env
```

Fill in `ANTHROPIC_API_KEY`, `AZURE_SPEECH_KEY`, and `AZURE_SPEECH_REGION` in `.env`. Then:

```bash
make dev
```

Open <http://localhost:8000>, click the mic, and talk. Without the Azure keys, the page runs in text mode: type into the box instead.

| Command | What it does |
|---|---|
| `make dev` | Install dependencies and run the server with auto-reload |
| `make test` | Unit tests (offline, no keys needed) |
| `make lint` | Ruff lint, format check, and mypy (strict) |
| `make chat` | Chat with the agent in the terminal, text only |
| `make eval` | Full evaluation → `evals/reports/latest/{report.md,results.json,chart.png}` |
| `make eval-check` | Regression gate: fails below `MIN_SUCCESS` (default 0.85) |
| `make up` | Run in Docker (`docker compose up --build`) |

## Evaluation results

The latest `make eval`. Full report: [evals/reports/latest/report.md](evals/reports/latest/report.md).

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

The scenarios cover booking, rescheduling, cancelling, FAQs, corrections, dialect variations (Najdi, Hijazi, Southern, Gulf), code-switching, noisy and ambiguous input, handoff triggers, and safety. Grading is deterministic: the calendar's final state, tool calls, handoff reason, and reply assertions. There is no LLM judge, so results are reproducible and cheap.

## Configuration

All settings live in `.env`; see [.env.example](.env.example).

| Variable | Default | Notes |
|---|---|---|
| `STT_PROVIDER` | `azure` | `azure`, `deepgram`, or `whisper` (local; `uv sync --extra whisper`) |
| `TTS_PROVIDER` | `azure` | `azure` or `elevenlabs` |
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `ollama` (a local model: free, offline, weaker in Saudi dialect) |
| `LLM_MODEL` / `LLM_EFFORT` | `claude-opus-5-5` / `low` | Low effort keeps time-to-first-token small for voice |
| `OLLAMA_MODEL` / `OLLAMA_NUM_CTX` | `gemma4:12b` / `16384` | Any Ollama model with tool calling; run `ollama pull <model>` first |
| `AZURE_TTS_VOICE` | `ar-SA-HamedNeural` | Any Azure `ar-SA` neural voice |
| `AZURE_STT_LANGUAGES` | `ar-SA` | e.g. `ar-SA,en-US` for continuous language identification |
| `AZURE_SEGMENTATION_SILENCE_MS` | `500` | How long a pause ends a turn |
| `BARGE_IN_MIN_CHARS` | `2` | Minimum partial transcript length that interrupts the agent |
| `LAHJA_TODAY` | *(unset)* | Pin "today" for repeatable demos |

## Project layout

```
src/lahja/   api · pipeline · stt · llm · tts · tools · booking · normalization · handoff · config
web/         index.html, app.js, AudioWorklets for capture and playback
evals/       scenarios/*.jsonl · runner · metrics · reports/latest
tests/       210 offline tests (fake LLM, STT, and TTS; in-memory calendar)
docs/        architecture · evaluation · demo script
```

## Known limitations

- **Latency depends on the model.** Claude Opus 5.5 always thinks. `effort: low` keeps it short, but a smaller model (`LLM_MODEL`) would cut time-to-first-token further, at some cost in accuracy. The eval suite is how to decide.
- **Barge-in relies on echo cancellation.** Without headphones, loud speakers can leak the agent's own voice into the mic and trigger a false interruption. `BARGE_IN_MIN_CHARS` trades sensitivity for robustness.
- **Code-switching inside a sentence** depends on the `ar-SA` recognizer, which often writes English words in Arabic script. The model copes, but recognition of English names is weaker.
- **Deepgram's Arabic support varies by model.** Check that your model supports `DEEPGRAM_LANGUAGE`. The faster-whisper fallback only emits finals, so barge-in uses speech onset instead of partials.
- **Scheduling is simplified.** One 30-minute slot per appointment, a single clinic, and no patient identity verification beyond name plus booking number.
- **The evals use synthetic speech.** Real callers bring accents, background noise, and overlapping speech that TTS-generated audio doesn't fully represent.
- **Synthetic data only.** No real patient data is stored; transcripts live in memory for the duration of a call.

## Roadmap

- **Phone calls:** a Twilio Media Streams adapter (μ-law 8 kHz ↔ PCM16) that plugs into the same `VoiceSession`.
- **Google Calendar and clinic PMS backends** behind `CalendarBackend`.
- **More verticals:** the tools and normalization layer carry over to other appointment businesses (clinics, salons, car service); the verticals differ mainly in catalog and prompt.
- **Confirmations by SMS or WhatsApp** after booking, with a reschedule link.
- **Evaluation:** recorded human speech, LLM-judged tone and politeness, and latency tracking over time in CI.
- **Speculative LLM start** on stable partial transcripts, to trim endpointing latency further.
